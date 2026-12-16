"""Freeze ordinary and expert answers together with expert-first consensus."""

import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .annotations import aggregate_votes, load_snapshot, save_snapshot
from .expert_queue import EXPERT_DATABASE
from .files import write_json

STANDARD = "standard_annotation"
EXPERT = "expert_review"


def _expert_answers(database: Path) -> list[dict]:
    if not database.is_file():
        return []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'expert_annotations'"
        ).fetchone():
            return []
        answers = []
        for row in connection.execute("""
            SELECT submission_id, report_id, window_id, species_id, expert_name, source,
                   response, created_at
            FROM expert_annotations ORDER BY rowid
        """):
            timestamp = datetime.fromisoformat(row["created_at"]).replace(tzinfo=UTC).isoformat()
            answers.append(
                {
                    "annotation_id": f"expert:{row['submission_id']}:{row['species_id']}",
                    "submission_id": row["submission_id"],
                    "window_id": row["window_id"],
                    "query_species_id": row["species_id"],
                    "annotator_name": row["expert_name"],
                    "expert_name": row["expert_name"],
                    "report_id": row["report_id"],
                    "expert_source": row["source"],
                    "response": row["response"],
                    "created_at": timestamp,
                    "provenance_title": EXPERT,
                }
            )
        return answers


def _snapshot_answers(snapshot: Path):
    path = snapshot / "answers.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def snapshot_expert_windows(snapshot: Path) -> set[str]:
    return {
        row["window_id"]
        for row in _snapshot_answers(snapshot)
        if row.get("provenance_title") == EXPERT
    }


def _tie_rows(expert_labels, answers):
    unsure = Counter(
        (row["window_id"], row["query_species_id"])
        for row in answers
        if row["response"] == "unsure"
    )
    for label in expert_labels:
        if label.response is None:
            yield [
                label.window_id,
                label.species_id,
                label.present,
                label.absent,
                unsure[label.window_id, label.species_id],
                "unsure",
                "tie" if label.present else "unsure_only",
            ]


def merge_annotation_snapshot(
    snapshot: Path, artifacts: Path, output: Path, *, force: bool = False
) -> Path:
    """Write a point-in-time merge. Explicitly selected merged snapshots stay frozen."""
    snapshot = snapshot.resolve()
    if (snapshot / "merge.json").is_file():
        return snapshot
    experts = _expert_answers(artifacts / EXPERT_DATABASE)
    if not experts and not force:
        return snapshot

    standard_labels = load_snapshot(snapshot)
    expert_labels = aggregate_votes(experts)
    merged = {(label.window_id, label.species_id): label for label in standard_labels}
    merged.update({(label.window_id, label.species_id): label for label in expert_labels})
    ties = list(_tie_rows(expert_labels, experts))

    def answers():
        for row in _snapshot_answers(snapshot):
            yield {**row, "provenance_title": STANDARD}
        yield from experts

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = save_snapshot(
            Path(temporary) / "snapshot", list(merged.values()), "merged_annotations", answers()
        )
        windows = snapshot / "windows.csv"
        if windows.is_file():
            copyfile(windows, staged / windows.name)
        with (staged / "expert_ties.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["window_id", "species_id", "present", "absent", "unsure", "response", "reason"]
            )
            writer.writerows(ties)
        write_json(
            staged / "merge.json",
            {
                "version": 1,
                "standard_snapshot": str(snapshot),
                "standard_raw_answers_available": (snapshot / "answers.jsonl").is_file(),
                "expert_answers": len(experts),
                "expert_pairs": len(expert_labels),
                "expert_ties": sum(row[-1] == "tie" for row in ties),
                "expert_unsure_only": sum(row[-1] == "unsure_only" for row in ties),
            },
        )
        staged.rename(output)
    return output
