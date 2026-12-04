"""Produce recording-disjoint predictions and select species decision thresholds."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold

from ..annotations import load_reference_seed_pairs
from ..catalog import Catalog
from ..files import write_json
from ..records import EmbeddingRow
from .multilabel import UNKNOWN_TARGET


def _reference_hashes(artifacts: Path) -> set[str]:
    hashes = set()
    for path in (artifacts / "species-imports").glob("*/receipt.json"):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("stage") not in {"metadata_committed", "refreshed", "complete"}:
            continue
        reference_species = {
            row["species_id"] for row in receipt.get("rows", {}).get("reference_media", [])
        }
        hashes.update(
            entry["content_hash"]
            for entry in receipt.get("inputs", [])
            if entry.get("content_hash")
            and entry.get("add_as_reference", entry["species_id"] in reference_species)
        )
    return hashes


@dataclass
class CrossValidation:
    rows: list[EmbeddingRow]
    targets: np.ndarray
    probabilities: np.ndarray
    folds: np.ndarray
    requested_folds: int
    seed: int

    @classmethod
    def plan(cls, rows: list[EmbeddingRow], targets: np.ndarray, folds: int, seed: int):
        probabilities = np.full(targets.shape, np.nan, dtype=np.float32)
        assignments = np.full(len(rows), -1, dtype=int)
        return cls(rows, targets, probabilities, assignments, folds, seed)

    def partitions(self):
        groups = [row.recording_id for row in self.rows]
        count = min(self.requested_folds, len(set(groups)))
        if count < 2:
            return
        splitter = GroupKFold(n_splits=count, shuffle=True, random_state=self.seed)
        for fold, (train, validation) in enumerate(splitter.split(self.rows, groups=groups), 1):
            self.folds[validation] = fold
            yield fold, train, validation

    def threshold_report(self, species_ids: tuple[str, ...]) -> dict:
        report = {}
        for column, species in enumerate(species_ids):
            targets = self.targets[:, column]
            probabilities = self.probabilities[:, column]
            available = np.isfinite(probabilities)
            known = targets != UNKNOWN_TARGET
            support = [
                len(
                    {
                        row.recording_id
                        for row, selected in zip(self.rows, targets == value, strict=True)
                        if selected
                    }
                )
                for value in (1, 0)
            ]
            threshold = 0.5
            reason = "oof_max_f1"
            if min(support) < 2:
                reason = "insufficient_positive_or_negative_recordings"
            elif not available[known].all():
                reason = "incomplete_known_pair_predictions"
            else:
                precision, recall, cutoffs = precision_recall_curve(
                    targets[known], probabilities[known]
                )
                total = precision[:-1] + recall[:-1]
                f1 = np.divide(
                    2 * precision[:-1] * recall[:-1],
                    total,
                    out=np.zeros_like(total),
                    where=total > 0,
                )
                # Prefer the higher cutoff when multiple cutoffs yield the same F1.
                threshold = float(cutoffs[len(f1) - 1 - np.argmax(f1[::-1])])
            report[species] = {
                "threshold": threshold,
                "method": reason,
                "present_recordings": support[0],
                "absent_recordings": support[1],
                "known_pairs": int(known.sum()),
                "scored_known_pairs": int((available & known).sum()),
                "scored_unknown_pairs": int((available & ~known).sum()),
            }
        return report

    def save(self, directory: Path, species_ids: tuple[str, ...], threshold_report: dict):
        with (directory / "cv_examples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["window_id", "recording_id", "validation_fold"])
            for row, fold in zip(self.rows, self.folds, strict=True):
                writer.writerow([row.window_id, row.recording_id, fold if fold > 0 else ""])
        np.save(directory / "cv_pred_probs.npy", self.probabilities, allow_pickle=False)
        np.save(directory / "cv_targets.npy", self.targets.astype(np.int8), allow_pickle=False)
        fold_reports = []
        for fold in sorted(set(self.folds) - {-1}):
            selected = self.folds == fold
            scored = np.isfinite(self.probabilities[selected]).any(axis=0)
            fold_reports.append(
                {
                    "fold": int(fold),
                    "validation_windows": int(selected.sum()),
                    "validation_recordings": len(
                        {
                            row.recording_id
                            for row, included in zip(self.rows, selected, strict=True)
                            if included
                        }
                    ),
                    "unavailable_species": [
                        species
                        for species, available in zip(species_ids, scored, strict=True)
                        if not available
                    ],
                }
            )
        write_json(
            directory / "cv_summary.json",
            {
                "version": 1,
                "species_ids": list(species_ids),
                "requested_folds": self.requested_folds,
                "actual_folds": len(fold_reports),
                "folds": fold_reports,
                "seed": self.seed,
                "thresholds": threshold_report,
            },
        )

    def save_binary_predictions(
        self, directory: Path, species_ids: tuple[str, ...], threshold_report: dict,
        *, artifacts: Path, snapshot: Path,
    ) -> None:
        seed_windows = {window_id for window_id, _ in load_reference_seed_pairs(snapshot)}
        reference_hashes = _reference_hashes(artifacts)
        thresholds = [threshold_report[species]["threshold"] for species in species_ids]
        query = """
            SELECT 1.0 * w.start_sample / w.sample_rate AS start_seconds,
                   COALESCE(MIN(p.path), r.path) AS source_path, r.content_hash
            FROM windows w
            JOIN recordings r USING (recording_id)
            LEFT JOIN recording_paths p USING (recording_id)
            WHERE w.window_id = ?
            GROUP BY w.window_id
        """
        with (
            Catalog(artifacts / "catalog.sqlite", read_only=True) as catalog,
            (directory / "cv_binary_predictions.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle,
        ):
            writer = csv.writer(handle)
            writer.writerow([
                "window_id", "recording_id", "validation_fold", "start_seconds",
                "source_path", "filename", *species_ids,
            ])
            for row, fold, scores in zip(self.rows, self.folds, self.probabilities, strict=True):
                if row.window_id in seed_windows:
                    continue
                start, source, digest = catalog.connection.execute(
                    query, (row.window_id,)
                ).fetchone()
                if digest in reference_hashes:
                    continue
                calls = [
                    int(float(score) >= threshold) if np.isfinite(score) else ""
                    for score, threshold in zip(scores, thresholds, strict=True)
                ]
                writer.writerow([
                    row.window_id, row.recording_id, fold if fold > 0 else "",
                    start, source, Path(source).name, *calls,
                ])
