"""Resolve local inference inputs and recording-level exclusions."""

import csv
import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .annotations import load_reference_hashes, load_reference_seed_pairs, load_snapshot
from .audio import identify_recording
from .records import RecordingRecord
from .sources import discover_recordings

DEFAULT_TIMEZONE = "America/Costa_Rica"
RECORDER_TIMESTAMP = re.compile(r"^.+_(\d{8}_\d{6})$")
SITE_NAMES = {"SWIFT29_2021-04-14": "SWIFT29"}


@dataclass(frozen=True)
class InferenceOptions:
    catalog: bool = False
    audio_dir: list[Path] | None = None
    manifest: Path | None = None
    model_run: Path | None = None
    selection: str = "unseen"
    snapshot: Path | None = None
    output_dir: Path | None = None
    timezone: str = DEFAULT_TIMEZONE
    site_from_parent: bool = False
    dry_run: bool = False
    skip_invalid: bool = False
    dataset_dir: Path | None = None
    cache_only: bool = False


@dataclass(frozen=True)
class Source:
    recording: RecordingRecord
    site: str | None
    start: datetime | None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _local_time(stamp: datetime, zone: ZoneInfo) -> datetime:
    if stamp.tzinfo is not None:
        return stamp.astimezone(zone)
    local = stamp.replace(tzinfo=zone)
    if local.utcoffset() != local.replace(fold=1).utcoffset():
        raise ValueError(f"Timestamp {stamp} is ambiguous or invalid in {zone}; supply an offset")
    return local


def filename_site(path: Path) -> str | None:
    return path.stem.split("_", 1)[0].strip() or None


def _source(recording, zone, *, parent_site=False, site=None, start=None) -> Source:
    folder = recording.path.parent.name
    if not site and parent_site:
        site = SITE_NAMES.get(folder, folder)
    site = site or filename_site(recording.path)
    match = RECORDER_TIMESTAMP.fullmatch(recording.path.stem)
    if start:
        stamp = datetime.fromisoformat(start)
    elif match:
        stamp = datetime.strptime(match[1], "%Y%m%d_%H%M%S")
    else:
        return Source(recording, site, None)
    return Source(recording, site, _local_time(stamp, zone))


def _external_paths(options):
    if options.manifest is None:
        for path in discover_recordings(tuple(options.audio_dir or ())):
            yield path, None, None
        return
    with options.manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "source_path" not in (reader.fieldnames or []):
            raise ValueError("Inference manifest requires a source_path column")
        for line, row in enumerate(reader, start=2):
            value = (row.get("source_path") or "").strip()
            if not value:
                raise ValueError(f"{options.manifest}:{line}: source_path is required")
            yield (
                (options.manifest.parent / value).resolve(),
                (row.get("site_id") or "").strip() or None,
                (row.get("recording_start") or "").strip() or None,
            )


def _deduplicate(sources):
    selected = {}
    for source in sources:
        rid = source.recording.recording_id
        previous = selected.get(rid)
        if previous is None:
            selected[rid] = source
            continue
        first = previous.start.astimezone(UTC) if previous.start else None
        second = source.start.astimezone(UTC) if source.start else None
        if (previous.site and source.site and previous.site != source.site) or (
            first and second and first != second
        ):
            raise ValueError(
                f"Conflicting site or recording time for identical audio: "
                f"{previous.recording.path} and {source.recording.path}"
            )
        recording = previous.recording if previous.recording.path.is_file() else source.recording
        selected[rid] = replace(
            previous, recording=recording, site=previous.site or source.site,
            start=previous.start or source.start,
        )
    return sorted(selected.values(), key=lambda source: str(source.recording.path).casefold())


def collect_sources(options, catalog, zone, failures):
    if options.catalog:
        return _deduplicate(
            _source(recording, zone, parent_site=True) for recording in catalog.recording_aliases()
        )
    sources = []
    for path, site, start in _external_paths(options):
        try:
            recording = identify_recording(path)
        except (OSError, ValueError, RuntimeError) as error:
            failures.append({"source_path": str(path), "error": str(error)})
            if not options.skip_invalid:
                raise
            continue
        sources.append(
            _source(recording, zone, parent_site=options.site_from_parent, site=site, start=start)
        )
    return _deduplicate(sources)


def _csv_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain {', '.join(columns)}")
        yield from reader


def _model_exclusions(model_run, provenance):
    try:
        partitions = {"train": set(), "test": set()}
        for row in _csv_rows(model_run / "split.csv", ("recording_id", "partition")):
            partitions[row["partition"]].add(row["recording_id"])
        settings = read_json(model_run / "config.json")
        cv_path = model_run / "cv_examples.csv"
        cv = set()
        if cv_path.exists() or settings["cv_folds"]:
            cv = {row["recording_id"] for row in _csv_rows(cv_path, ("recording_id",))}
        holdout = partitions["test"] | set(provenance["held_out_recordings"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot establish unseen recordings for {model_run}: {error}") from error
    return holdout, partitions["train"] | cv


def recording_exclusions(artifacts, options, model_run, latest, window_recordings):
    metadata = model_run / "annotations.json"
    provenance = read_json(metadata) if metadata.is_file() else {}
    snapshots = {Path(path) for path in (provenance.get("snapshot"), latest.get("snapshot")) if path}
    reasons = {}
    if options.selection == "unseen":
        holdout, seen = _model_exclusions(model_run, provenance)
        reasons.update(dict.fromkeys(seen, "training_or_cv"))
        reasons.update(dict.fromkeys(holdout, "held_out_test"))
    snapshot = None
    if options.selection == "unlabeled":
        snapshot = options.snapshot or (Path(latest["snapshot"]) if latest.get("snapshot") else None)
        if snapshot is None:
            raise ValueError("Unlabeled selection requires a local annotation snapshot")
        snapshots.add(snapshot)
        for label in load_snapshot(snapshot):
            if label.response is not None and label.window_id in window_recordings:
                reasons[window_recordings[label.window_id]] = "resolved_label"
    for path in snapshots:
        for window_id, _ in load_reference_seed_pairs(path):
            if window_id in window_recordings:
                reasons[window_recordings[window_id]] = "reference_seed"
    for path in (artifacts / "seeds").glob("*/receipt.json"):
        receipt = read_json(path)
        if receipt.get("state") == "complete":
            for template in receipt.get("templates", []):
                reasons[template["recording_id"]] = "reference_seed_receipt"
    return reasons, load_reference_hashes(artifacts), snapshot, snapshots
