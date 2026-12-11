"""Read ranked suggestions and append local expert annotations."""

import csv
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from .annotations import load_snapshot
from .catalog import Catalog

REPORT_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
RESPONSES = ("present", "absent", "unsure")
SPECIES_LIST = Path(__file__).resolve().parents[2] / "specieslist.csv"
EXPERT_DATABASE = "expert-decisions.sqlite"


def _has_expert_annotations(connection: sqlite3.Connection) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'expert_annotations'"
    ).fetchone() is not None


def reviewed_windows(artifacts: Path) -> set[str]:
    database = artifacts / EXPERT_DATABASE
    if not database.is_file():
        return set()
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        if not _has_expert_annotations(connection):
            return set()
        rows = connection.execute("SELECT DISTINCT window_id FROM expert_annotations")
        return {window for (window,) in rows}


def _displayed_species() -> list[str]:
    with SPECIES_LIST.open(encoding="utf-8-sig", newline="") as handle:
        return sorted(
            {row["code"] for row in csv.DictReader(handle, delimiter="\t") if row["display"] == "1"}
        )


def _expert_name(value: object) -> str:
    name = value.strip() if isinstance(value, str) else ""
    if not name or len(name) > 128 or not name.isprintable():
        raise ValueError("Enter an expert name of at most 128 printable characters")
    return name


class ExpertQueue:
    def __init__(self, artifacts: Path):
        self.reports = artifacts / "expert-suggestions"
        self.catalog = artifacts / "catalog.sqlite"
        self.decisions = artifacts / EXPERT_DATABASE

    def _report(self, report_id: str) -> Path:
        if not isinstance(report_id, str) or not REPORT_ID.fullmatch(report_id):
            raise ValueError("Invalid expert suggestion report")
        directory = self.reports / report_id
        if (
            not (directory / "summary.json").is_file()
            or not (directory / "suggestions.csv").is_file()
        ):
            raise FileNotFoundError("Expert suggestion report is unavailable")
        return directory / "suggestions.csv"

    def _rows(self, report_id: str) -> list[dict]:
        with self._report(report_id).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _latest_report(self) -> str | None:
        for directory in sorted(self.reports.glob("*"), reverse=True):
            if REPORT_ID.fullmatch(directory.name):
                try:
                    self._report(directory.name)
                except FileNotFoundError:
                    continue
                return directory.name
        return None

    def discard_legacy_decisions(self) -> None:
        """Remove the retired replace-in-place table without touching expert annotations."""
        if not self.decisions.is_file():
            return
        with closing(sqlite3.connect(self.decisions)) as connection, connection:
            connection.execute("DROP TABLE IF EXISTS decisions")

    @staticmethod
    def _create_table(connection: sqlite3.Connection) -> None:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS expert_annotations (
                submission_id TEXT NOT NULL,
                report_id TEXT NOT NULL,
                window_id TEXT NOT NULL,
                species_id TEXT NOT NULL,
                expert_name TEXT NOT NULL,
                source TEXT NOT NULL CHECK (source IN ('suggestion', 'additional_species')),
                response TEXT NOT NULL CHECK (response IN ('present', 'absent', 'unsure')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (submission_id, species_id)
            )
        """)

    def _saved_answers(self, report: str, name: str) -> dict[str, dict[str, str]]:
        if not self.decisions.is_file():
            return {}
        name = name.casefold()
        with closing(sqlite3.connect(self.decisions)) as connection:
            if not _has_expert_annotations(connection):
                return {}
            answers = {}
            for expert, window, species, response in connection.execute(
                """
                SELECT expert_name, window_id, species_id, response FROM expert_annotations
                WHERE report_id = ? ORDER BY rowid
                """,
                (report,),
            ):
                if expert.casefold() == name:
                    answers.setdefault(window, {})[species] = response
            return answers

    def payload(self, expert_name: str | None = None) -> dict:
        report = self._latest_report()
        if report is None:
            return {"report_id": None, "clips": [], "species_ids": []}

        summary = json.loads((self.reports / report / "summary.json").read_text(encoding="utf-8"))
        snapshot = summary.get("snapshot")
        saved = (
            self._saved_answers(report, _expert_name(expert_name))
            if expert_name is not None
            else {}
        )
        paths = {}
        if self.catalog.is_file():
            with Catalog(self.catalog, read_only=True) as catalog:
                paths = catalog.audio_paths()

        clips = {}
        for row in self._rows(report):
            window, species = row["window_id"], row["species_id"]
            if window not in clips:
                path = paths.get(window)
                clips[window] = {
                    "window_id": window,
                    "audio_url": f"/expert/media/{report}/{quote(window, safe='')}.wav"
                    if path is not None and path.is_file()
                    else None,
                    "suggestions": [],
                    "present_species": [],
                    "saved_answers": saved.get(window, {}),
                }
            clips[window]["suggestions"].append(
                {
                    "species_id": species,
                    "kind": row["kind"],
                    "saved_label": row["saved_label"],
                    "presence_score": float(row["presence_score"]),
                }
            )
        if snapshot:
            for label in load_snapshot(Path(snapshot)):
                if label.window_id in clips and label.response == "present":
                    clips[label.window_id]["present_species"].append(label.species_id)
        return {
            "report_id": report,
            "clips": list(clips.values()),
            "species_ids": _displayed_species(),
        }

    def media(self, report: str, window: str) -> Path | None:
        if not self.catalog.is_file() or not any(
            row["window_id"] == window for row in self._rows(report)
        ):
            return None
        with Catalog(self.catalog, read_only=True) as catalog:
            return catalog.audio_path(window)

    def save(self, data: dict) -> dict:
        if not isinstance(data, dict):
            raise ValueError("Expected an expert review object")
        report, window, name, submission = (
            data.get(field) for field in ("report_id", "window_id", "expert_name", "submission_id")
        )
        name = _expert_name(name)
        if not isinstance(submission, str) or not re.fullmatch(r"[a-f0-9]{32}", submission):
            raise ValueError("Invalid submission ID")
        suggestions = {
            row["species_id"] for row in self._rows(report) if row["window_id"] == window
        }
        if not suggestions:
            raise ValueError("This window is not in the report")
        allowed = suggestions.union(_displayed_species())
        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers or not answers.keys() <= allowed:
            raise ValueError("Choose at least one species from the clip")
        if any(response not in RESPONSES for response in answers.values()):
            raise ValueError("Response must be present, absent, or unsure")
        rows = [
            (
                report,
                window,
                species,
                name,
                "suggestion" if species in suggestions else "additional_species",
                response,
            )
            for species, response in sorted(answers.items())
        ]

        with closing(sqlite3.connect(self.decisions)) as connection, connection:
            self._create_table(connection)
            connection.execute("BEGIN IMMEDIATE")
            saved = connection.execute(
                """
                SELECT report_id, window_id, species_id, expert_name, source, response
                FROM expert_annotations WHERE submission_id = ? ORDER BY species_id
                """,
                (submission,),
            ).fetchall()
            if saved:
                if saved != rows:
                    raise ValueError("This submission ID already belongs to a different review")
                return {"saved": len(saved)}
            connection.executemany(
                """
                INSERT INTO expert_annotations
                    (submission_id, report_id, window_id, species_id, expert_name, source, response)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                ((submission, *row) for row in rows),
            )
        return {"saved": len(rows)}
