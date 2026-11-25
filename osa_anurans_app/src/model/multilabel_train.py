"""Fit and evaluate independent species outputs on known annotation pairs."""

import csv
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..config import AppConfig
from ..files import write_json
from .dataloader import ProbeDataset
from .datasets import select_test_recordings
from .model import MULTILABEL_TASK, LinearProbe, ProbeArtifact, choose_device, save_artifact
from .multilabel import MultilabelDataset, recording_coverage
from .train import _configuration_metadata, validate_training_settings

logger = logging.getLogger(__name__)
UNKNOWN_TARGET = -1


def _fit_probe(train: ProbeDataset, config: AppConfig, device: str) -> LinearProbe:
    """Train on known binary targets, masking unknowns before calculating loss."""
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = LinearProbe(len(train[0][0]), train.targets.shape[1]).to(device)
    loader = DataLoader(train, batch_size=config.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    model.train()
    for epoch in range(config.epochs):
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        known_pairs = 0
        for embeddings, targets in loader:
            targets = targets.to(device)
            known = targets != UNKNOWN_TARGET
            logits = model(embeddings.to(device))[known]
            known_targets = targets[known]
            loss = F.binary_cross_entropy_with_logits(logits, known_targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            count = known_targets.numel()
            known_pairs += count
            loss_sum += loss.detach() * count
            correct += ((logits.detach() >= 0) == known_targets).sum()
        logger.info(
            "Epoch [%d/%d], Loss: %.4f, Accuracy: %.2f%%",
            epoch + 1,
            config.epochs,
            loss_sum.item() / known_pairs,
            100 * correct.item() / known_pairs,
        )
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Nonfinite probe parameters; classifier was not saved")
    return model


def _evaluate(artifact: ProbeArtifact, dataset: ProbeDataset, batch_size: int) -> dict:
    """Report binary metrics per species and micro accuracy over known pairs."""
    targets = dataset.targets
    known = targets != UNKNOWN_TARGET
    predicted = np.zeros_like(known)
    loss_sum = 0.0
    for start, (embeddings, batch_targets) in enumerate(DataLoader(dataset, batch_size=batch_size)):
        logits = artifact.predict_logits(embeddings.numpy())
        batch_known = batch_targets != UNKNOWN_TARGET
        loss_sum += F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits)[batch_known], batch_targets[batch_known], reduction="sum"
        ).item()
        offset = start * batch_size
        predicted[offset : offset + len(logits)] = logits >= 0

    per_class = {}
    for index, species in enumerate(artifact.species_ids):
        actual = targets[:, index]
        selected = predicted[:, index]
        positive = actual == 1
        negative = actual == 0
        tp = int((selected & positive).sum())
        fp = int((selected & negative).sum())
        fn = int((~selected & positive).sum())
        positives = tp + fn
        negatives = int(negative.sum())
        per_class[species] = {
            "present": positives,
            "absent": negatives,
            "predicted_present": tp + fp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / positives if positives else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if positives else None,
            "specificity": (negatives - fp) / negatives if negatives else None,
        }
    pairs = int(known.sum())
    return {
        "windows": len(dataset),
        "known_pairs": pairs,
        "accuracy": float((predicted[known] == targets[known]).mean()) if pairs else None,
        "loss": loss_sum / pairs if pairs else None,
        "per_class": per_class,
    }


def _report_test_results(test: dict, recording_count: int) -> None:
    """Print the held-out summary and metrics for each independently scored species."""
    if not test["known_pairs"]:
        logger.info("Test set: unavailable; no recordings held out with both targets in training")
        return
    logger.info(
        "Test set: %d known pairs across %d recordings | Loss: %.4f | Accuracy: %.2f%%",
        test["known_pairs"],
        recording_count,
        test["loss"],
        100 * test["accuracy"],
    )
    columns = "%-10s %8s %8s %10s %10s %9s %7s %12s"
    logger.info(
        columns,
        "Species",
        "Present",
        "Absent",
        "Pred. pres",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
    )
    for species, values in test["per_class"].items():
        precision, recall, f1, specificity = (
            "n/a" if values[key] is None else format(values[key], spec)
            for key, spec in (
                ("precision", ".1%"),
                ("recall", ".1%"),
                ("f1", ".3f"),
                ("specificity", ".1%"),
            )
        )
        logger.info(
            columns,
            species,
            values["present"],
            values["absent"],
            values["predicted_present"],
            precision,
            recall,
            f1,
            specificity,
        )


def _partition(dataset: MultilabelDataset, species_ids: tuple[str, ...], held_out: set[str]):
    """Build one target vector per window with at least one usable known pair."""
    columns = {species: index for index, species in enumerate(species_ids)}
    targets_by_window = defaultdict(list)
    for (window_id, species_id), label in dataset.labels.items():
        response = label.response
        if species_id in columns and response is not None:
            targets_by_window[window_id].append((columns[species_id], int(response == "present")))

    partitions = []
    for test in (False, True):
        rows = [
            row
            for row in dataset.rows.values()
            if row.window_id in targets_by_window and (row.recording_id in held_out) == test
        ]
        targets = np.full((len(rows), len(species_ids)), UNKNOWN_TARGET, dtype=np.float32)
        for index, row in enumerate(rows):
            for column, value in targets_by_window[row.window_id]:
                targets[index, column] = value
        partitions.append(ProbeDataset(rows, targets))
    return partitions


def _write_split(path: Path, species_ids: tuple[str, ...], train: ProbeDataset, test: ProbeDataset):
    """Record usable targets and preserve the partition contract for candidate generation."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window_id", "recording_id", "species_id", "partition", "used", "target"])
        for partition, dataset in (("train", train), ("test", test)):
            for row, targets in zip(dataset.rows, dataset.targets, strict=True):
                for species, target in zip(species_ids, targets, strict=True):
                    if target != UNKNOWN_TARGET:
                        writer.writerow(
                            [
                                row.window_id,
                                row.recording_id,
                                species,
                                partition,
                                True,
                                "present" if target else "absent",
                            ]
                        )


def train_multilabel_classifier(
    dataset: MultilabelDataset, output_dir: Path, config: AppConfig
) -> set[str] | None:
    """Save a probe and return its holdout, or None when no species has both targets."""
    validate_training_settings(output_dir, config)
    if not dataset.embedding_windows:
        raise ValueError(f"No local embeddings for configuration {dataset.config_id}")
    coverage = recording_coverage(dataset)
    species_ids = tuple(
        item.species_id for item in coverage if item.present_recordings and item.absent_recordings
    )
    supported = set(species_ids)
    skipped = sorted(set(dataset.species_ids) - supported)
    if skipped:
        logger.warning("Species without both present and absent targets: %s", ", ".join(skipped))
    if not species_ids:
        return None

    examples = []
    similarity_recordings = {}
    for (window_id, species), label in dataset.labels.items():
        response = label.response
        recording = dataset.rows[window_id].recording_id
        if species in supported and response is not None:
            examples.append((recording, (species, response)))
        elif response == "present":
            # Preserve a positive seed for similarity when the probe has no output for this species.
            similarity_recordings[species] = min(
                recording, similarity_recordings.get(species, recording)
            )
    held_out = select_test_recordings(
        examples,
        config.test_fraction,
        config.seed,
        protected_recordings=frozenset(similarity_recordings.values()),
    )
    train, test = _partition(dataset, species_ids, held_out)
    device = choose_device(config.device)
    logger.info("Multilabel probe device %s, species %s", device, ", ".join(species_ids))
    model = _fit_probe(train, config, device)
    artifact = ProbeArtifact(
        model, species_ids, dataset.config_id, output_dir.name, device, task=MULTILABEL_TASK
    )
    metrics = {
        "task": MULTILABEL_TASK,
        "train": _evaluate(artifact, train, config.batch_size),
        "test": _evaluate(artifact, test, config.batch_size),
        "held_out_evaluation_available": bool(len(test)),
        "seed": config.seed,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_artifact(artifact, output_dir)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "skipped_species.json", skipped)
    write_json(output_dir / "config.json", _configuration_metadata(config))
    _write_split(output_dir / "split.csv", species_ids, train, test)
    _report_test_results(metrics["test"], len(held_out))
    return held_out
