"""Parallel hidden-state mixing and fold-local supervision audits."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .multilabel import UNKNOWN_TARGET
from .probe_pu import pu_loss

SYNTHETIC = 128
CONCENTRATION = 0.2
BETA = 2.0


@dataclass(frozen=True)
class Trial:
    architecture: str = "mlp"
    objective: str = "bce"
    manifold: bool = False
    multimix: bool = False

    @property
    def hierarchy(self):
        return self.objective == "focal-tree-min"

    @property
    def pu(self):
        return self.objective in ("vpu", "pu-mlc")

    @property
    def branches(self):
        return tuple(name for name in ("manifold", "multimix") if getattr(self, name)) or ("clean",)


TRIALS = {
    "species-bce": Trial(architecture="linear"),
    "mlp": Trial(),
    "mlp-both": Trial(manifold=True, multimix=True),
    "mlp-hierarchy": Trial(objective="focal-tree-min"),
    "mlp-both-hierarchy": Trial(manifold=True, multimix=True, objective="focal-tree-min"),
    "mlp-vpu": Trial(objective="vpu"),
    "mlp-pu-mlc": Trial(objective="pu-mlc"),
}


def mixed_targets(weights, targets, contributors):
    """Track mathematical support separately from floating-point weights."""
    unknown = targets == UNKNOWN_TARGET
    missing = contributors.float() @ unknown.float() > 0
    values = weights @ targets.masked_fill(unknown, 0)
    return values.clamp(0, 1).masked_fill(missing, UNKNOWN_TARGET)


def _weight(name, losses):
    if len(losses) == 1:
        return 1.0
    return 2 / 3 if name == "manifold" else 1 / 3


def combine(losses):
    if not losses:
        return None
    if len(losses) == 1:
        return next(iter(losses.values()))
    return sum(loss * _weight(name, losses) for name, loss in losses.items())


def _streams(seed):
    return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))


def _counts(trial, keys):
    return {name: dict.fromkeys(keys, 0) for name in trial.branches}


def _record(counts, mask):
    for key, n in zip(counts, mask.sum(axis=0).tolist(), strict=True):
        counts[key] += n


def audit_masks(train, trial, keys, config):
    """Replay the training sampler and pairings without loading any embeddings."""
    loader = DataLoader(
        train.targets,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    pairs, _, _ = _streams(config.seed)
    counts = pu_counts(keys) if trial.pu else _counts(trial, keys)
    for _ in range(config.epochs):
        for batch in loader:
            if trial.pu:
                record_pu(counts, batch == 1)
                continue
            known = batch.numpy() != UNKNOWN_TARGET
            if trial.manifold:
                _record(counts["manifold"], known & known[pairs.permutation(len(batch))])
            if trial.multimix:
                _record(counts["multimix"], np.broadcast_to(known.all(0), (SYNTHETIC, len(keys))))
            if "clean" in counts:
                _record(counts["clean"], known)
    return counts


def pu_counts(keys):
    return {
        name: dict.fromkeys(keys, 0)
        for name in ("positive", "unlabeled", "missing_positive_batches", "singleton_batches")
    }


def record_pu(counts, positive):
    totals = positive.sum(0).tolist()
    for key, n in zip(counts["positive"], totals, strict=True):
        if n:
            counts["positive"][key] += n
            counts["unlabeled"][key] += len(positive)
            counts["singleton_batches"][key] += int(len(positive) == 1)
        else:
            counts["missing_positive_batches"][key] += 1


class TrainingStep:
    def __init__(self, trial, keys, seed, objective):
        self.trial = trial
        self.objective = objective
        self.pairs, self.beta, self.dirichlet = _streams(seed)
        self.counts = pu_counts(keys) if trial.pu else _counts(trial, keys)
        self.steps = Counter()
        self.empty = Counter()
        self.total = Counter()
        self.active = Counter()
        self.self_pairs = 0
        self.singletons = 0
        self.effective = Counter()
        self.effective_batches = Counter()
        self.target_slots = Counter()
        self.weighted_loss = Counter()

    def _weights(self, name, batch, device):
        if name == "manifold":
            index = self.pairs.permutation(batch)
            self.self_pairs += int((index == np.arange(batch)).sum())
            lam = self.beta.beta(BETA, BETA, size=batch)
            weights = np.diag(lam)
            weights[np.arange(batch), index] += 1 - lam
            contributors = weights > 0
        else:
            weights = self.dirichlet.dirichlet(np.full(batch, CONCENTRATION), size=SYNTHETIC)
            # A Dirichlet sample has full support even if a coefficient underflows.
            contributors = np.ones_like(weights, dtype=bool)
        return (
            torch.as_tensor(weights, dtype=torch.float32, device=device),
            torch.as_tensor(contributors, device=device),
        )

    def __call__(self, model, inputs, targets):
        self.singletons += int(len(inputs) == 1)
        if self.trial.pu:
            positive = targets == 1
            record_pu(self.counts, positive)
            name = self.trial.objective
            if not positive.any():
                self.empty[name] += 1
                return self._finish({})
            loss = pu_loss(model, inputs, positive, name, self.pairs, self.beta)
            return self._finish({name: loss})

        losses = {}
        hidden = model.hidden(inputs) if self.trial.manifold or self.trial.multimix else None
        for name in self.trial.branches:
            labels = targets
            if hidden is not None:
                weights, contributors = self._weights(name, len(inputs), inputs.device)
                labels = mixed_targets(weights, targets, contributors)
            known = labels != UNKNOWN_TARGET
            self.target_slots[name] += labels.numel()
            _record(self.counts[name], known)
            if not known.any():
                self.empty[name] += 1
                continue
            if hidden is not None:
                distinct = contributors.sum(dim=1) > 1
                rows = int((known.any(dim=1) & distinct).sum())
                self.effective[name] += rows
                self.effective_batches[name] += int(rows > 0)
            logits = model(inputs) if hidden is None else model.classifier(weights @ hidden)
            loss = (
                self.objective(logits, labels)
                if self.objective is not None
                else F.binary_cross_entropy_with_logits(logits[known], labels[known])
            )
            losses[name] = loss
        return self._finish(losses)

    def _finish(self, losses):
        for name, loss in losses.items():
            value = loss.detach().item()
            self.total[name] += value
            self.weighted_loss[name] += value * _weight(name, losses)
            self.active[name] += 1
        self.steps["+".join(losses) or "skipped"] += 1
        return combine(losses)

    def report(self):
        return {
            "retained": {"positive": self.counts["positive"]} if self.trial.pu else self.counts,
            **({"pu_counts": self.counts} if self.trial.pu else {}),
            "effective_batches": self.effective_batches,
            "target_slots": self.target_slots,
            "weighted_loss_sum": self.weighted_loss,
            "updates": sum(self.active.values()) - self.steps["manifold+multimix"],
            "steps": self.steps,
            "empty_batches": self.empty,
            "self_pairs": self.self_pairs,
            "singleton_batches": self.singletons,
            "mean_losses": {k: self.total[k] / n for k, n in self.active.items()},
            "mixed_rows_with_supervision": self.effective,
            "inactive": [k for k in self.trial.branches if k != "clean" and not self.effective[k]],
        }
