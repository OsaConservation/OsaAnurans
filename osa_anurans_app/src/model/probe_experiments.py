"""Compare taxonomy-aware probes on one saved recording-grouped benchmark."""

import csv
import hashlib
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from ..files import write_json
from ..pipeline import load_multilabel_local, new_run_id
from .dataloader import ProbeDataset
from .datasets import select_test_recordings
from .model import (
    MULTILABEL_TASK,
    MLPProbe,
    ProbeArtifact,
    choose_device,
    load_artifact,
    save_artifact,
)
from .multilabel import UNKNOWN_TARGET, recording_coverage
from .multilabel_cv import CrossValidation
from .multilabel_train import _fit_probe, _known_examples, _partition
from .probe_mixing import BETA, CONCENTRATION, SYNTHETIC, TRIALS, TrainingStep, audit_masks
from .probe_pu import PU_SETTINGS
from .probe_reports import compare
from .taxonomy import FocalTreeMin, Taxonomy, read_taxonomy
from .train import validate_training_settings

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
SCHEDULE = {"epochs": 100, "batch_size": 128, "learning_rate": 0.01}
SETTINGS = ("seed", "cv_folds", "test_fraction", "epochs", "batch_size", "learning_rate", "device")


def _supported(targets):
    return (targets == 0).any(axis=0) & (targets == 1).any(axis=0)


def _metrics(rows, keys, targets, scores, calls=None):
    recordings = np.asarray([row.recording_id for row in rows])
    result = {}
    for column, key in enumerate(keys):
        labels = targets[:, column]
        known = labels != UNKNOWN_TARGET
        scored = known & np.isfinite(scores[:, column])
        truth = labels[scored]
        values = scores[scored, column]
        item = {
            "assessed": int(known.sum()),
            "scored": int(scored.sum()),
            "present_recordings": len(set(recordings[known & (labels == 1)])),
            "absent_recordings": len(set(recordings[known & (labels == 0)])),
            "average_precision": None,
            "precision_at_20": None,
        }
        if len(values):
            ranked = np.argsort(-values, kind="stable")[:20]
            item["precision_at_20"] = float(truth[ranked].mean())
        if (truth == 1).any() and (truth == 0).any():
            item["average_precision"] = float(average_precision_score(truth, values))
        if calls is not None:
            decisions = calls[scored, column]
            tp = int(((truth == 1) & decisions).sum())
            positives, predicted = int(truth.sum()), int(decisions.sum())
            item.update(
                precision=tp / predicted if predicted else None,
                recall=tp / positives if positives else None,
                f1=2 * tp / (positives + predicted) if positives else None,
            )
        result[key] = item
    return result


def _predict(artifact, dataset, batch_size):
    return np.vstack(
        [
            artifact.predict_probabilities(
                dataset.store.read_batch(dataset.rows[i : i + batch_size])
            )
            for i in range(0, len(dataset), batch_size)
        ]
    )


def _fit_trial(trial, tree, train, evaluation, config, device, directory):
    spec = TRIALS[trial]
    hierarchical = spec.hierarchy
    keys = tree.keys if hierarchical else tree.species
    targets = tree.targets(train.targets) if hierarchical else train.targets
    examples = _known_examples(ProbeDataset(train.rows, targets))
    gamma = 2.0 if hierarchical else None
    objective = FocalTreeMin(tree, gamma) if hierarchical else None
    audit = audit_masks(examples, spec, keys, config)
    write_json(directory / "mask_audit.json", audit)
    for name, counts in audit.items():
        if spec.pu and name != "positive":
            continue
        if not any(counts.values()):
            logger.warning("%s has no supervised targets in %s", name, directory)

    if spec.pu:
        write_json(directory / "pu_pool.json", [row.window_id for row in examples.rows])
    step = TrainingStep(spec, keys, config.seed, objective)
    torch.manual_seed(config.seed)
    model = None
    if spec.architecture == "mlp":
        model = MLPProbe(len(examples[0][0]), len(keys))
    start = perf_counter()
    model = _fit_probe(examples, config, device, step=step, model=model)
    if step.counts != audit:
        raise RuntimeError("Retained targets differ from preflight audit")
    seconds = perf_counter() - start
    artifact = ProbeArtifact(
        model, keys, train.rows[0].config_id, trial, device, task=MULTILABEL_TASK
    )
    training = step.report()
    paths = tree.paths[: len(keys)]
    training["targets_by_rank"] = {
        name: {
            rank: sum(
                counts[key] for key, path in zip(keys, paths, strict=True) if len(path) == depth
            )
            for depth, rank in enumerate(("family", "genus", "species"), 1)
        }
        for name, counts in training["retained"].items()
    }
    report = {
        "modeled_species": list(tree.species),
        "node_keys": keys,
        "node_paths": tree.paths if hierarchical else tree.paths[: len(keys)],
        "gamma": gamma,
        "settings": {**asdict(spec), "hierarchy": hierarchical},
        "seed": config.seed,
        "training": training,
        "fit_seconds": seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "known_training_targets": dict(zip(keys, (targets >= 0).sum(axis=0).tolist(), strict=True)),
    }
    if objective is not None:
        report["loss_by_rank"] = objective.loss_by_rank()
        logger.info("%s training loss by rank: %s", trial, report["loss_by_rank"])
    if evaluation is None:
        return artifact, report
    raw = _predict(artifact, evaluation, config.batch_size)
    scores = tree.project_scores(raw) if hierarchical else raw
    evaluation_targets = tree.targets(evaluation.targets) if hierarchical else evaluation.targets
    return artifact, raw, scores, evaluation_targets, report


def _subset(data, indices, columns):
    return ProbeDataset(
        [data.rows[index] for index in indices], data.targets[np.ix_(indices, columns)]
    )


def _group_scope(tree, index):
    path = tree.paths[index]
    return {code for code, leaf in zip(tree.species, tree.paths) if leaf[: len(path)] == path}


def _development_trial(
    trial, tree, development, folds, mapping, config, device, directory, split_seed, *, inner=False
):
    keys = tree.species if not TRIALS[trial].hierarchy else tree.keys
    targets = (
        development.targets if not TRIALS[trial].hierarchy else tree.targets(development.targets)
    )
    cv = CrossValidation.plan(development.rows, targets, config.cv_folds, config.seed)
    if inner:
        cv.seed = split_seed
        for _ in cv.partitions():
            pass
    else:
        cv.folds[:] = folds
    folds = cv.folds
    raw_oof = np.full_like(cv.probabilities, np.nan)
    calls = np.zeros_like(cv.probabilities, dtype=bool)
    reports = []
    for fold in sorted(set(folds) - {-1}):
        fit = np.flatnonzero(folds != fold)
        validation = np.flatnonzero(folds == fold)
        columns = np.flatnonzero(_supported(development.targets[fit]))
        species = tuple(tree.species[column] for column in columns)
        unavailable = {
            code: "insufficient_training_support" for code in tree.species if code not in species
        }
        if not species:
            reports.append({"fold": int(fold), "unavailable_species": unavailable})
            continue
        fold_tree = Taxonomy.project(mapping, species)
        evaluation = _subset(development, validation, columns)
        fit_directory = directory / f"fold-{fold}"
        training = _subset(development, fit, columns)
        artifact, raw, scores, actual, report = _fit_trial(
            trial,
            fold_tree,
            training,
            evaluation,
            config,
            device,
            fit_directory,
        )
        report.update(trial=trial, fold=int(fold), unavailable_species=unavailable)
        if report["training"]["inactive"]:
            logger.warning(
                "No effective mixing for %s in %s", report["training"]["inactive"], fit_directory
            )
        if not inner and report["training"]["updates"]:
            thresholds = _development_trial(
                trial,
                fold_tree,
                training,
                None,
                mapping,
                config,
                device,
                fit_directory / "threshold-cv",
                split_seed,
                inner=True,
            )
            artifact.thresholds = {k: item["threshold"] for k, item in thresholds.items()}
            report["thresholds"] = thresholds
        decisions = scores >= artifact.presence_cutoffs()
        if TRIALS[trial].hierarchy:
            decisions = fold_tree.close_calls(decisions)
        if not report["training"]["updates"]:
            scores = np.full_like(scores, np.nan)
            raw = np.full_like(raw, np.nan)
            decisions.fill(False)
        report["metrics"] = _metrics(
            evaluation.rows, report["node_keys"], actual, scores, decisions
        )
        report["pooled_nodes"] = []
        for index, key in enumerate(report["node_keys"]):
            target_index = keys.index(key)
            if key not in species and _group_scope(fold_tree, index) != _group_scope(
                tree, target_index
            ):
                continue
            report["pooled_nodes"].append(key)
            cv.probabilities[validation, target_index] = scores[:, index]
            raw_oof[validation, target_index] = raw[:, index]
            calls[validation, target_index] = decisions[:, index]
        if inner or not report["training"]["updates"]:
            reports.append(report)
            continue
        save_artifact(artifact, fit_directory)
        write_json(fit_directory / "evaluation.json", report)
        np.savez_compressed(
            fit_directory / "validation.npz",
            raw=raw,
            scores=scores,
            targets=actual,
            calls=decisions,
        )
        reports.append(report)
    if inner:
        directory.mkdir(exist_ok=True, parents=True)
        thresholds = cv.threshold_report(keys)
        cv.save(directory, keys, thresholds)
        write_json(directory / "folds.json", reports)
        return thresholds
    cv.save(directory, keys, {})
    np.save(directory / "cv_calls.npy", calls, allow_pickle=False)
    write_json(
        directory / "development_metrics.json",
        _metrics(development.rows, keys, cv.targets, cv.probabilities, calls),
    )
    np.save(directory / "cv_raw_scores.npy", raw_oof, allow_pickle=False)
    write_json(directory / "folds.json", reports)
    return cv, calls, reports


def _select_species(dataset, include, pause):
    known = set(dataset.species_ids)
    if set(include or ()) & set(pause):
        raise ValueError("Species cannot be both requested and paused")
    unknown = (set(include or ()) | set(pause)) - known
    if unknown:
        raise ValueError("Species missing from annotation snapshot: " + ", ".join(sorted(unknown)))
    requested = tuple(sorted((set(include) if include else known) - set(pause)))
    coverage = [item for item in recording_coverage(dataset) if item.species_id in requested]
    return requested, tuple(
        item.species_id for item in coverage if item.present_recordings and item.absent_recordings
    )


def _saved_holdout(directory, config_id):
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if metadata["embedding_config_id"] != config_id:
        raise ValueError("Saved holdout uses a different embedding configuration")
    with (directory / "split.csv").open(encoding="utf-8", newline="") as handle:
        return {row["recording_id"] for row in csv.DictReader(handle) if row["partition"] == "test"}


def score_experimental_probe(directory: Path, embeddings: np.ndarray, device: str = "cpu"):
    """Reload an experimental fit using its saved taxonomy and score projection."""
    artifact = load_artifact(directory, device)
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    raw = artifact.predict_probabilities(embeddings)
    # Legacy folds predate explicit trial settings.
    hierarchical = report.get("settings", {}).get("hierarchy", report["trial"] != "species-bce")
    if not hierarchical:
        return raw, raw, raw >= artifact.presence_cutoffs()
    tree = Taxonomy(tuple(report["modeled_species"]), tuple(map(tuple, report["node_paths"])))
    if tree.keys != artifact.species_ids:
        raise ValueError("Experimental taxonomy does not match the model's output columns")
    scores = tree.project_scores(raw)
    return raw, scores, tree.close_calls(scores >= artifact.presence_cutoffs())


def run_probe_experiments(
    config,
    *,
    snapshot=None,
    embedding_config=None,
    taxonomy=None,
    species_catalog=None,
    include=None,
    pause=(),
    benchmark=None,
    holdout_model=None,
):
    """Compare local BCE, Focal Tree-Min and PU probes on development folds."""
    directory = config.artifacts / "probe-experiments" / new_run_id()
    saved = None
    if benchmark is not None:
        if any(
            (snapshot, embedding_config, taxonomy, species_catalog, include, pause, holdout_model)
        ):
            raise ValueError("A saved benchmark already defines inputs, species, and holdout")
        saved = json.loads((benchmark / "benchmark.json").read_text(encoding="utf-8"))
        if saved["version"] != 1:
            raise ValueError("Unsupported probe benchmark format")
        config = replace(config, **saved["settings"])
        snapshot = Path(saved["snapshot"])
        embedding_config = saved["embedding_config"]
        taxonomy = benchmark / "taxonomy.json"
    if not saved or "trials" not in saved:
        config = replace(config, **SCHEDULE)
    validate_training_settings(directory, config)
    if config.cv_folds < 2:
        raise ValueError("Probe experiments require at least two requested CV folds")
    dataset = load_multilabel_local(
        config, snapshot=snapshot, config_id=embedding_config, merge_expert=saved is None
    )
    source = (taxonomy or ROOT / "hierarchy.json").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if saved is None:
        requested, supported = _select_species(dataset, include, pause)
        mapping = read_taxonomy(
            source,
            species_catalog or ROOT / "specieslist.csv",
            tuple(sorted(set(supported) | set(include or ()))),
        )
        examples = [
            (dataset.rows[window].recording_id, (species, label.response))
            for (window, species), label in dataset.labels.items()
            if species in supported and label.response is not None
        ]
        held_out = (
            _saved_holdout(holdout_model, dataset.config_id)
            if holdout_model
            else select_test_recordings(examples, config.test_fraction, config.seed)
        )
    else:
        if digest != saved["taxonomy_sha256"]:
            raise ValueError("Saved taxonomy checksum does not match")
        requested = tuple(saved["requested_species"])
        supported = tuple(saved["benchmark_species"])
        pause = saved["paused_species"]
        mapping = {key: tuple(path) for key, path in saved["species_paths"].items()}
        held_out = set(saved["held_out_recordings"])
    development, test = _partition(dataset, supported, held_out, cv=True)
    columns = np.flatnonzero(_supported(development.targets))
    final_species = tuple(supported[index] for index in columns)
    tree = Taxonomy.project(mapping, final_species)
    development = _subset(development, np.arange(len(development)), columns)
    test = _subset(test, np.arange(len(test)), columns)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "taxonomy.json").write_bytes(source)
    manifest = {
        "version": 1,
        "snapshot": str(dataset.snapshot),
        "embedding_config": dataset.config_id,
        "settings": {key: getattr(config, key) for key in SETTINGS},
        "taxonomy_sha256": digest,
        "species_paths": mapping,
        "requested_species": requested,
        "paused_species": sorted(pause),
        "benchmark_species": supported,
        "modeled_species": final_species,
        "excluded_species": {
            code: "insufficient_training_support" for code in requested if code not in final_species
        },
        "node_paths": tree.paths,
        "held_out_recordings": sorted(held_out),
        "mlp": "Linear(d,1024) -> ReLU -> Linear(1024,outputs) -> sigmoid",
        "seeds": [config.seed + i for i in range(3)],
        "pu": PU_SETTINGS,
        "trials": {
            key: {**asdict(value), "hierarchy": value.hierarchy} for key, value in TRIALS.items()
        },
        "mixing": {
            "beta": BETA,
            "concentration": CONCENTRATION,
            "synthetic": SYNTHETIC,
            "manifold_weight": 2 / 3,
            "multimix_weight": 1 / 3,
        },
        "optimizer": "AdamW",
        "weight_decay": 1e-6,
        "schedule": "cosine",
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    write_json(directory / "benchmark.json", manifest)
    if not final_species:
        write_json(
            directory / "coverage.json", [vars(item) for item in recording_coverage(dataset)]
        )
        raise ValueError(f"No species with positive and negative training support. See {directory}")
    folds = CrossValidation.plan(
        development.rows, development.targets, config.cv_folds, config.seed
    )
    if saved is None:
        for _ in folds.partitions():
            pass
    else:
        with (benchmark / "split.csv").open(encoding="utf-8", newline="") as handle:
            assignments = list(csv.DictReader(handle))
        observed = [row.window_id for row in (*development.rows, *test.rows)]
        if observed != [row["window_id"] for row in assignments]:
            raise ValueError("Local benchmark windows differ from the saved split")
        for name, targets in (("development", development.targets), ("holdout", test.targets)):
            if not np.array_equal(
                targets, np.load(benchmark / f"{name}_targets.npy", allow_pickle=False)
            ):
                raise ValueError(f"Local {name} targets differ from the saved benchmark")
        folds.folds[:] = [int(row["fold"]) for row in assignments[: len(development)]]
        groups = {}
        for row, fold in zip(development.rows, folds.folds, strict=True):
            if groups.setdefault(row.recording_id, fold) != fold:
                raise ValueError("A recording crosses development folds")
        if len(set(folds.folds)) < 2:
            raise ValueError("A benchmark requires at least two development folds")
    with (directory / "split.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window_id", "recording_id", "partition", "fold"])
        writer.writerows(
            (row.window_id, row.recording_id, "development", fold)
            for row, fold in zip(development.rows, folds.folds, strict=True)
        )
        writer.writerows((row.window_id, row.recording_id, "holdout", "") for row in test.rows)
    np.save(directory / "development_targets.npy", development.targets, allow_pickle=False)
    np.save(directory / "holdout_targets.npy", test.targets, allow_pickle=False)
    if (folds.folds < 1).any():
        raise ValueError(f"At least two development recordings are required. See {directory}")
    device = choose_device(config.device)
    results = {}
    for trial in TRIALS:
        results[trial] = []
        for seed in manifest["seeds"]:
            trial_dir = directory / trial / f"seed-{seed}"
            trial_dir.mkdir(parents=True)
            logger.info("Training %s, seed %d", trial, seed)
            results[trial].append(
                _development_trial(
                    trial,
                    tree,
                    development,
                    folds.folds,
                    mapping,
                    replace(config, seed=seed),
                    device,
                    trial_dir,
                    config.seed,
                )
            )
    compare(directory, development, final_species, results, manifest["seeds"], _metrics)
    if benchmark is not None and (benchmark / "metrics.json").exists():
        previous = json.loads((benchmark / "metrics.json").read_text(encoding="utf-8"))
        current = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))

        def common_pairs(metrics):
            return next(
                (
                    r.get("scored_assessed_pairs")
                    for r in metrics.get("ranking", [])
                    if r.get("eligible")
                ),
                None,
            )

        before, after = common_pairs(previous), common_pairs(current)
        write_json(
            directory / "coverage_change.json",
            {
                "benchmark": str(benchmark),
                "previous_common_pairs": before,
                "current_common_pairs": after,
                "change": after - before if None not in (before, after) else None,
            },
        )
    return directory
