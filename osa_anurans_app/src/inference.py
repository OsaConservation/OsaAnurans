"""Score a selected local dataset without changing the training corpus."""

import csv
import json
import logging
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from tqdm import tqdm

from .audio import file_hash, recording_windows
from .bacpipe_adapter import CHECKPOINT_FILE, BacpipePerch
from .catalog import Catalog
from .external_dataset import cached_rows, inventory
from .files import write_json
from .inference_inputs import (
    InferenceOptions,
    collect_sources,
    read_json,
    recording_exclusions,
)
from .inference_outputs import Activity, clip_header
from .model.dataloader import EmbeddingStore
from .model.model import MULTILABEL_TASK, load_artifact
from .pipeline import new_run_id

logger = logging.getLogger(__name__)


def _model_path(config, options, catalog):
    if options.model_run is not None:
        return options.model_run.resolve()
    compatible_ids = set(catalog.config_ids()) if options.catalog else None
    required = ("model.json", "model.pt", "metrics.json", "split.csv", "annotations.json")
    for run in sorted((config.artifacts / "runs").glob("*"), reverse=True):
        if not all((run / name).is_file() for name in required):
            continue
        metadata = read_json(run / "model.json")
        if metadata.get("task") == MULTILABEL_TASK and (
            compatible_ids is None or metadata.get("embedding_config_id") in compatible_ids
        ):
            return run.resolve()
    raise ValueError("No compatible completed multilabel model found; specify --model-run")


def _prepare(config, options, catalog, zone, summary):
    model_run = _model_path(config, options, catalog)
    model = load_artifact(model_run, config.device)
    if model.task != MULTILABEL_TASK:
        raise ValueError("Inference requires a trained multilabel model")
    for name in (*model.species_ids, model.config_id):
        if not isinstance(name, str) or name in {"", ".", ".."} or any(
            char in name for char in '/\\:<>|"*?'
        ):
            raise ValueError(f"Invalid model species or embedding configuration ID: {name!r}")
    latest_path = config.artifacts / "latest.json"
    latest = read_json(latest_path) if latest_path.is_file() else {}
    if options.dataset_dir:
        uid, sources = inventory(config, options.dataset_dir, zone)
        summary["dataset_uuid"] = uid
    else:
        sources = collect_sources(options, catalog, zone, summary["failures"])
    windows = {
        source.recording.recording_id: recording_windows(source.recording) for source in sources
    }
    window_recordings = {
        window.window_id: window.recording_id for group in windows.values() for window in group
    }
    if catalog is not None:
        window_recordings.update(catalog.connection.execute(
            "SELECT window_id, recording_id FROM windows"
        ))
    reasons, reference_hashes, snapshot, seed_snapshots = recording_exclusions(
        config.artifacts, options, model_run, latest, window_recordings
    )
    selected = []
    for source in sources:
        recording = source.recording
        rid = recording.recording_id
        reason = "reference_audio" if recording.content_hash in reference_hashes else reasons.get(rid)
        if reason:
            summary["excluded"].append({
                "recording_id": rid, "source_path": str(recording.path), "site_id": source.site,
                "clips": len(windows[rid]), "reason": reason,
            })
            continue
        selected.append(source)
    if options.dataset_dir:
        cached = cached_rows(options.dataset_dir, selected, model.config_id, model.embedding_dimension)
    else:
        cached = _cached_rows(catalog, model, selected, windows)
    if options.catalog:
        for source in selected:
            recording = source.recording
            rid = recording.recording_id
            if rid not in cached:
                summary["excluded"].append({
                    "recording_id": rid, "source_path": str(recording.path), "site_id": source.site,
                    "clips": len(windows[rid]), "reason": "no_compatible_cached_embeddings",
                })
        selected = [source for source in selected if source.recording.recording_id in cached]
    summary.update(
        model_run=str(model_run),
        embedding_config_id=model.config_id,
        species_ids=list(model.species_ids),
        thresholds=dict(zip(model.species_ids, map(float, model.presence_cutoffs()), strict=True)),
        snapshot=str(snapshot.resolve()) if snapshot else None,
        seed_snapshots=sorted(str(path) for path in seed_snapshots),
        selected_recordings=len(selected),
        estimated_clips=sum(len(windows[source.recording.recording_id]) for source in selected),
        excluded_recordings=len(summary["excluded"]),
        excluded_clips=sum(item["clips"] for item in summary["excluded"]),
        missing_site=sum(source.site is None for source in selected),
        missing_recording_start=sum(source.start is None for source in selected),
    )
    return model, selected, windows, cached


def _cached_rows(catalog, model, selected, windows):
    if catalog is None:
        return {}
    selected_ids = {source.recording.recording_id for source in selected}
    groups = defaultdict(list)
    for row in catalog.embedding_rows(model.config_id):
        if row.recording_id in selected_ids:
            groups[row.recording_id].append(row)
    return {
        rid: rows for rid, rows in groups.items()
        if [row.window_id for row in rows] == [window.window_id for window in windows[rid]]
        and all(path.is_file() for path in {row.path for row in rows})
    }


def _score(model, vectors, rows, store, batch_size):
    count = len(rows) if rows else len(vectors)
    output = []
    for start in range(0, count, batch_size):
        end = start + batch_size
        batch = store.read_batch(rows[start:end]) if rows else vectors[start:end]
        if batch.shape[1] != model.embedding_dimension:
            raise ValueError("Embedding feature dimension does not match the saved probe")
        scores = model.predict_probabilities(batch)
        if scores.shape != (len(batch), len(model.species_ids)) or not np.isfinite(scores).all():
            raise ValueError("Invalid prediction matrix")
        output.append(scores)
    return np.concatenate(output)


def _embed(model, backend, recording, windows):
    frames = backend.prepare_audio(recording.path)
    if len(frames) != len(windows):
        raise ValueError(f"Audio/window alignment mismatch: {recording.path}")
    vectors = np.asarray(backend.embed_frames(frames), dtype=np.float32)
    if vectors.shape != (len(windows), model.embedding_dimension) or not np.isfinite(vectors).all():
        raise ValueError(f"Embedding/window alignment mismatch: {recording.path}")
    return vectors


def _score_sources(config, options, stage, model, selected, windows, cached, summary):
    activity = Activity(model.species_ids)
    store = EmbeddingStore()
    backend = None
    cutoffs = model.presence_cutoffs()
    with (
        tqdm(
            total=len(selected) - len(cached), desc="Generating embeddings", unit="recording",
            disable=None if len(selected) > len(cached) else True,
        ) as progress,
        (stage / "clip_predictions.csv").open("w", newline="", encoding="utf-8") as output,
        (stage / "embedding_rows.csv").open("w", newline="", encoding="utf-8") as index,
    ):
        writer = csv.writer(output)
        writer.writerow(clip_header(model.species_ids))
        mapping = csv.writer(index)
        mapping.writerow(["window_id", "recording_id", "embedding_path", "row_index"])
        for source in selected:
            recording = source.recording
            rid = recording.recording_id
            group = windows[rid]
            rows = cached.get(rid)
            if not rows:
                progress.set_postfix_str(recording.path.name)
                try:
                    if file_hash(recording.path) != recording.content_hash:
                        raise ValueError(f"Audio content changed since indexing: {recording.path}")
                except (OSError, ValueError) as error:
                    progress.update()
                    _record_failure(summary, options, recording, error)
                    continue
                if backend is None:
                    artifacts = config.artifacts
                    if not (artifacts / "checkpoints" / CHECKPOINT_FILE).is_file():
                        artifacts = stage
                    backend = BacpipePerch(artifacts, device=config.device)
                    if backend.config_id != model.config_id:
                        raise ValueError(
                            f"Perch configuration {backend.config_id} cannot generate "
                            f"embeddings for model configuration {model.config_id}"
                        )
            try:
                vectors = None
                if not rows:
                    try:
                        vectors = _embed(model, backend, recording, group)
                    finally:
                        progress.update()
                scores = _score(model, vectors, rows, store, config.batch_size)
            except (OSError, ValueError, RuntimeError) as error:
                _record_failure(summary, options, recording, error)
                continue
            if rows:
                summary["cache_hits"] += 1
                mapping.writerows(
                    (row.window_id, rid, row.path.resolve(), row.row_index) for row in rows
                )
            else:
                relative = Path("embeddings", "perch_v2", model.config_id, f"{rid}.npy")
                (stage / relative).parent.mkdir(parents=True, exist_ok=True)
                np.save(stage / relative, vectors, allow_pickle=False)
                mapping.writerows(
                    (window.window_id, rid, relative, i) for i, window in enumerate(group)
                )
                summary["cache_misses"] += 1
            activity.write_clips(writer, source, group, scores, scores >= cutoffs)
            summary["scored_recordings"] += 1
            summary["scored_clips"] += len(group)
            if not source.site or source.start is None:
                summary["unplottable_recordings"] += 1
                summary["unplottable_clips"] += len(group)
    activity.save(stage)


def _record_failure(summary, options, recording, error):
    summary["failures"].append({
        "recording_id": recording.recording_id,
        "source_path": str(recording.path),
        "error": str(error),
    })
    if not options.skip_invalid:
        raise error
    logger.warning("Skipping %s: %s", recording.path, error)


def run_inference(config, options: InferenceOptions) -> Path | None:
    if sum(map(bool, (options.catalog, options.audio_dir, options.manifest, options.dataset_dir))) != 1:
        raise ValueError("Select one of --catalog, --audio-dir, --manifest or --dataset-dir")
    if options.cache_only and not options.dataset_dir:
        raise ValueError("--cache-only requires --dataset-dir")
    if options.selection not in {"unseen", "unlabeled", "all"}:
        raise ValueError(f"Invalid recording selection: {options.selection}")
    if options.snapshot is not None and options.selection != "unlabeled":
        raise ValueError("--snapshot requires --selection unlabeled")
    try:
        zone = ZoneInfo(options.timezone)
    except ZoneInfoNotFoundError as error:
        raise ValueError(f"Unknown timezone: {options.timezone}") from error
    base = options.dataset_dir / "runs" if options.dataset_dir else config.artifacts / "inference"
    destination = (options.output_dir or base / new_run_id()).resolve()
    if options.dataset_dir and not destination.is_relative_to(options.dataset_dir.resolve() / "runs"):
        raise ValueError("Dataset outputs must stay inside its runs directory")
    if destination.exists():
        raise ValueError(f"Inference output must be a new directory: {destination}")
    catalog_path = config.artifacts / "catalog.sqlite"
    if options.catalog and not catalog_path.is_file():
        raise ValueError(f"Import the local corpus first; catalog missing: {catalog_path}")
    summary = {
        "selection": options.selection,
        "timezone": zone.key,
        "output_dir": str(destination),
        "input": {
            "catalog": str(catalog_path.resolve()) if options.catalog else None,
            "audio_dirs": [str(path.resolve()) for path in options.audio_dir or ()],
            "manifest": str(options.manifest.resolve()) if options.manifest else None,
            "site_from_parent": options.catalog or options.site_from_parent,
        },
        "excluded": [],
        "failures": [],
        "cache_hits": 0,
        "cache_misses": 0,
        "scored_recordings": 0,
        "scored_clips": 0,
        "unplottable_recordings": 0,
        "unplottable_clips": 0,
    }
    stage = None
    if not options.dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        with (
            Catalog(catalog_path, read_only=True) if catalog_path.is_file() and not options.dataset_dir else nullcontext()
        ) as catalog:
            model, selected, windows, cached = _prepare(config, options, catalog, zone, summary)
        summary["indexed_cache_hits"] = len(cached)
        summary["indexed_cache_misses"] = len(selected) - len(cached)
        print("Inference model:", summary["model_run"], flush=True)
        print("Inference output:", destination, flush=True)
        if stage is None:
            print(json.dumps(summary, indent=2))
            return None
        _score_sources(config, options, stage, model, selected, windows, cached, summary)
        summary["failed_recordings"] = len(summary["failures"])
        summary["status"] = "completed_with_failures" if summary["failures"] else "completed"
        write_json(stage / "run_summary.json", summary)
        if destination.exists():
            raise ValueError(f"Inference output already exists: {destination}")
        stage.rename(destination)
    except (Exception, KeyboardInterrupt) as error:
        if stage is not None:
            summary.update(
                status="failed", error=str(error), failed_recordings=len(summary["failures"])
            )
            write_json(stage / "run_summary.json", summary)
            logger.error("Inference failure report: %s", stage / "run_summary.json")
        raise
    print(f"Scored {summary['scored_clips']} clips from {summary['scored_recordings']} recordings")
    return destination
