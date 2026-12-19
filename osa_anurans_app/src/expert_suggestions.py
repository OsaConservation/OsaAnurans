"""Rank local expert annotation suggestions from recording-grouped CV scores."""

import csv
import json
import math
from collections import Counter
from dataclasses import astuple, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cleanlab.filter import find_label_issues

from .annotation_merge import snapshot_expert_windows
from .annotations import load_reference_seed_pairs, load_snapshot
from .config import AppConfig
from .expert_queue import reviewed_windows
from .files import write_json
from .model.multilabel import UNKNOWN_TARGET
from .pipeline import latest_classifier_run, new_run_id


@dataclass(frozen=True)
class CVExample:
    window_id: str
    recording_id: str
    validation_fold: int


@dataclass(frozen=True)
class Suggestion:
    kind: str
    window_id: str
    recording_id: str
    species_id: str
    validation_fold: int
    saved_label: str
    presence_score: float
    priority_score: float
    species_rank: int


def _load_cv(directory: Path):
    summary_path = directory / "cv_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"No CV results in {directory}. Select a model trained with grouped CV.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    species = tuple(summary["species_ids"])
    folds = summary["actual_folds"]
    if summary["version"] != 1 or folds < 2 or not species or len(set(species)) != len(species):
        raise ValueError("Expert suggestions require a supported CV run with at least two folds")

    with (directory / "cv_examples.csv").open(newline="", encoding="utf-8") as handle:
        examples = [
            CVExample(row["window_id"], row["recording_id"], int(row["validation_fold"]))
            for row in csv.DictReader(handle)
        ]
    with (directory / "split.csv").open(newline="", encoding="utf-8") as handle:
        held_out = {
            row["recording_id"] for row in csv.DictReader(handle) if row["partition"] == "test"
        }
    fold_by_recording = {}
    for example in examples:
        fold = example.validation_fold
        if (
            not 1 <= fold <= folds
            or example.recording_id in held_out
            or fold_by_recording.setdefault(example.recording_id, fold) != fold
        ):
            raise ValueError("Invalid recording membership in CV examples")
    if len({row.window_id for row in examples}) != len(examples):
        raise ValueError("Duplicate window IDs in CV examples")
    if set(fold_by_recording.values()) != set(range(1, folds + 1)):
        raise ValueError("CV examples do not cover every recorded fold")

    scores = np.load(directory / "cv_pred_probs.npy", allow_pickle=False)
    targets = np.load(directory / "cv_targets.npy", allow_pickle=False)
    shape = (len(examples), len(species))
    if scores.shape != shape or targets.shape != shape:
        raise ValueError("CV matrices do not match the window and species indexes")
    if not np.isin(targets, (UNKNOWN_TARGET, 0, 1)).all():
        raise ValueError("Invalid CV targets")
    if not np.all(np.isnan(scores) | ((scores >= 0) & (scores <= 1))):
        raise ValueError("Invalid CV presence scores")
    return examples, species, scores, targets


def _rank_species(examples, species, scores, targets, eligible, unassessed, limit):
    known = np.flatnonzero(eligible & (targets != UNKNOWN_TARGET))
    recordings = [
        len({examples[index].recording_id for index in known if targets[index] == response})
        for response in (0, 1)
    ]
    issues = []
    if min(recordings) >= 2:
        probabilities = scores[known]
        flagged = find_label_issues(
            targets[known],
            np.column_stack((1 - probabilities, probabilities)),
            n_jobs=1,
        )
        issues = [
            (index, 1 - float(scores[index]) if targets[index] == 1 else float(scores[index]))
            for index in known[flagged]
        ]

    missing = [(index, float(scores[index])) for index in np.flatnonzero(unassessed)]
    issues.sort(key=lambda pair: (-pair[1], examples[pair[0]].window_id))
    missing.sort(key=lambda pair: (-pair[1], examples[pair[0]].window_id))
    suggestions = []
    for kind, ranked in (("check_label", issues), ("check_unassessed", missing[:limit])):
        for rank, (index, priority) in enumerate(ranked, 1):
            example = examples[index]
            saved_label = {-1: "unknown", 0: "absent", 1: "present"}[targets[index]]
            suggestions.append(
                Suggestion(
                    kind,
                    example.window_id,
                    example.recording_id,
                    species,
                    example.validation_fold,
                    saved_label,
                    float(scores[index]),
                    priority,
                    rank,
                )
            )
    return suggestions, {
        "scored_known_pairs": len(known),
        "cleanlab_run": min(recordings) >= 2,
        "absent_recordings": recordings[0],
        "present_recordings": recordings[1],
        "label_issues": len(issues),
        "unassessed_above_minimum": len(missing),
        "unassessed_suggestions": min(limit, len(missing)),
    }


def generate_expert_suggestions(
    config: AppConfig,
    *,
    model_directory: Path | None = None,
    min_presence: float = 0.5,
    limit_per_species: int = 20,
) -> Path:
    """Write ranked suggestions and provenance to a new local directory."""
    if not math.isfinite(min_presence) or not 0 <= min_presence <= 1:
        raise ValueError("min_presence must be between zero and one")
    if type(limit_per_species) is not int or limit_per_species < 1:
        raise ValueError("limit_per_species must be a positive integer")
    directory = model_directory or latest_classifier_run(config)
    if directory is None:
        raise ValueError(
            "No saved classifier selected. Train with CV or specify --model-directory."
        )
    directory = directory.resolve()
    examples, species_ids, scores, targets = _load_cv(directory)
    metadata = json.loads((directory / "annotations.json").read_text(encoding="utf-8"))
    snapshot = Path(metadata["snapshot"])
    labels = {
        (label.window_id, label.species_id): label.response for label in load_snapshot(snapshot)
    }
    seeds = load_reference_seed_pairs(snapshot)
    reviewed = reviewed_windows(config.artifacts) | snapshot_expert_windows(snapshot)
    unreviewed = np.array([example.window_id not in reviewed for example in examples], dtype=bool)
    resolved_windows = {window for (window, _), label in labels.items() if label is not None}
    annotated = np.array(
        [example.window_id in resolved_windows for example in examples], dtype=bool
    )

    suggestions = []
    by_species = {}
    expected_targets = {None: UNKNOWN_TARGET, "present": 1, "absent": 0}
    for column, species in enumerate(species_ids):
        pairs = [(example.window_id, species) for example in examples]
        if not np.array_equal(
            targets[:, column], [expected_targets[labels.get(pair)] for pair in pairs]
        ):
            raise ValueError(f"CV targets for {species} do not match the saved snapshot")
        presence = scores[:, column]
        eligible = unreviewed & np.isfinite(presence) & np.array(
            [pair not in seeds for pair in pairs], dtype=bool
        )
        unassessed = eligible & annotated & (presence >= min_presence)
        unassessed &= np.array([pair not in labels for pair in pairs], dtype=bool)
        ranked, counts = _rank_species(
            examples,
            species,
            presence,
            targets[:, column],
            eligible,
            unassessed,
            limit_per_species,
        )
        suggestions.extend(ranked)
        by_species[species] = counts
    # Keep Cleanlab flags first. Interleave species by rank for unassessed pairs.
    suggestions.sort(
        key=lambda item: (
            item.kind != "check_label",
            item.species_rank if item.kind == "check_unassessed" else 0,
            -item.priority_score,
            item.species_id,
            item.window_id,
        )
    )
    counts = Counter(item.kind for item in suggestions)
    parent = config.artifacts / "expert-suggestions"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / new_run_id()
    with TemporaryDirectory(dir=parent) as temporary:
        staging = Path(temporary) / "suggestions"
        staging.mkdir()
        with (staging / "suggestions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["priority", *Suggestion.__dataclass_fields__])
            for priority, item in enumerate(suggestions, 1):
                writer.writerow([priority, *astuple(item)])
        write_json(
            staging / "summary.json",
            {
                "version": 1,
                "model_directory": str(directory),
                "snapshot": str(snapshot),
                "cleanlab_version": version("cleanlab"),
                "min_presence": min_presence,
                "limit_per_species": limit_per_species,
                "label_issues": counts["check_label"],
                "unassessed_suggestions": counts["check_unassessed"],
                "species": by_species,
            },
        )
        staging.rename(output)
    return output
