"""Fit and evaluate independent species outputs on known annotation pairs."""

import csv
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..config import AppConfig, validate_cv_folds
from ..files import write_json
from .dataloader import ProbeDataset
from .datasets import select_test_recordings
from .model import MULTILABEL_TASK, LinearProbe, ProbeArtifact, choose_device, save_artifact
from .multilabel import UNKNOWN_TARGET, MultilabelDataset, recording_coverage
from .multilabel_cv import CrossValidation
from .train import _configuration_metadata, validate_training_settings

logger = logging.getLogger(__name__)


def _fit_probe(train: ProbeDataset, config: AppConfig, device: str, *, step=None, model=None) -> torch.nn.Module:
    """Train on known binary targets, masking unknowns before calculating loss."""
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    if model is None:
        model = LinearProbe(len(train[0][0]), train.targets.shape[1])
    model = model.to(device)
    # Nested CV revisits the same frozen vectors every epoch. Bound the per-fit cache.
    data = train
    if step is not None and len(train) * train[0][0].nbytes <= 128 * 1024**2:
        data = torch.utils.data.TensorDataset(
            torch.from_numpy(train.store.read_batch(train.rows)), torch.from_numpy(train.targets)
        )
    loader = DataLoader(data, batch_size=config.batch_size, shuffle=True, generator=generator)
    if step is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-6)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    model.train()
    for epoch in range(config.epochs):
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        known_pairs = 0
        updates = 0
        for embeddings, targets in loader:
            targets = targets.to(device)
            known = targets != UNKNOWN_TARGET
            if not known.any():
                continue
            if step is None:
                logits = model(embeddings.to(device))[known]
                known_targets = targets[known]
                loss = F.binary_cross_entropy_with_logits(logits, known_targets)
            else:
                loss = step(model, embeddings.to(device), targets)
                if loss is None:
                    continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            updates += 1
            if step is not None:
                continue
            count = known_targets.numel()
            known_pairs += count
            loss_sum += loss.detach() * count
            correct += ((logits.detach() >= 0) == known_targets).sum()
        if step is not None:
            if updates:
                schedule.step()
            continue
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
    cutoffs = artifact.presence_cutoffs()
    loss_sum = 0.0
    for start, (embeddings, batch_targets) in enumerate(DataLoader(dataset, batch_size=batch_size)):
        logits = artifact.predict_logits(embeddings.numpy())
        batch_known = batch_targets != UNKNOWN_TARGET
        loss_sum += F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits)[batch_known], batch_targets[batch_known], reduction="sum"
        ).item()
        offset = start * batch_size
        predicted[offset : offset + len(logits)] = (
            torch.from_numpy(logits).sigmoid().numpy() >= cutoffs
        )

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
            "threshold": float(cutoffs[index]),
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
    columns = "%-10s %8s %8s %10s %9s %10s %9s %7s %12s"
    logger.info(
        columns,
        "Species",
        "Present",
        "Absent",
        "Pred. pres",
        "Threshold",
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
            f"{values['threshold']:.3f}",
            precision,
            recall,
            f1,
            specificity,
        )


def _partition(
    dataset: MultilabelDataset, species_ids: tuple[str, ...], held_out: set[str], *, cv: bool
):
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
            if (row.recording_id in held_out) == test
            and (row.window_id in targets_by_window or (cv and not test))
        ]
        targets = np.full((len(rows), len(species_ids)), UNKNOWN_TARGET, dtype=np.float32)
        for index, row in enumerate(rows):
            for column, value in targets_by_window[row.window_id]:
                targets[index, column] = value
        partitions.append(ProbeDataset(rows, targets))
    return partitions


def _known_examples(dataset: ProbeDataset) -> ProbeDataset:
    indices = np.flatnonzero((dataset.targets != UNKNOWN_TARGET).any(axis=1))
    return ProbeDataset([dataset.rows[index] for index in indices], dataset.targets[indices])


def _run_cv(
    train: ProbeDataset, species_ids: tuple[str, ...], config: AppConfig, device: str
) -> CrossValidation:
    cv = CrossValidation.plan(train.rows, train.targets, config.cv_folds, config.seed)
    for fold, fit_indices, validation in cv.partitions():
        targets = train.targets[fit_indices]
        columns = np.flatnonzero((targets == 1).any(axis=0) & (targets == 0).any(axis=0))
        if not len(columns):
            logger.warning("CV fold %d has no species with both targets in training", fold)
            continue
        examples = _known_examples(
            ProbeDataset([train.rows[index] for index in fit_indices], targets[:, columns])
        )
        fold_species = tuple(species_ids[index] for index in columns)
        logger.info(
            "CV fold %d | %d training windows | %d validation windows | %d species",
            fold,
            len(examples),
            len(validation),
            len(columns),
        )
        model = _fit_probe(examples, config, device)
        artifact = ProbeArtifact(
            model,
            fold_species,
            train.rows[0].config_id,
            f"fold-{fold}",
            device,
            task=MULTILABEL_TASK,
        )
        for start in range(0, len(validation), config.batch_size):
            indices = validation[start : start + config.batch_size]
            vectors = train.store.read_batch([train.rows[index] for index in indices])
            cv.probabilities[np.ix_(indices, columns)] = artifact.predict_probabilities(vectors)
    return cv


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
    validate_cv_folds(config.cv_folds)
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
    train, test = _partition(dataset, species_ids, held_out, cv=bool(config.cv_folds))
    device = choose_device(config.device)
    cv = None
    threshold_report = {}
    if config.cv_folds:
        cv = _run_cv(train, species_ids, config, device)
        threshold_report = cv.threshold_report(species_ids)
        train = _known_examples(train)
        logger.info(
            "Selected out-of-fold thresholds for %d/%d species",
            sum(item["method"] == "oof_max_f1" for item in threshold_report.values()),
            len(species_ids),
        )
    logger.info("Multilabel probe device %s, species %s", device, ", ".join(species_ids))
    model = _fit_probe(train, config, device)
    artifact = ProbeArtifact(
        model,
        species_ids,
        dataset.config_id,
        output_dir.name,
        device,
        task=MULTILABEL_TASK,
        thresholds={species: item["threshold"] for species, item in threshold_report.items()},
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
    if cv is not None:
        cv.save(output_dir, species_ids, threshold_report)
        cv.save_binary_predictions(
            output_dir, species_ids, threshold_report,
            artifacts=config.artifacts, snapshot=dataset.snapshot,
        )
    _report_test_results(metrics["test"], len(held_out))
    return held_out
