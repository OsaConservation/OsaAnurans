"""Isolated recording inventories and verified, recording-local embedding matrices."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np

from .annotations import load_reference_hashes
from .audio import file_hash, recording_windows
from .catalog import Catalog
from .files import write_json
from .inference_inputs import _source, collect_sources, read_json
from .records import EmbeddingRow, RecordingRecord


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inside(root, *parts):
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Path escapes dataset: {path}")
    return path


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def check_paths(config, workspace, roots):
    workspace = workspace.resolve()
    artifacts = config.artifacts.resolve()
    protected = [p.resolve() for p in config.audio_roots]
    protected.append((config.species_manifest_path.parent / "references").resolve())
    if workspace.is_relative_to(artifacts):
        if (
            not workspace.is_relative_to(artifacts / "inference-datasets")
            or workspace == artifacts / "inference-datasets"
        ):
            raise ValueError("Choose a dedicated inference-datasets workspace")
    elif artifacts.is_relative_to(workspace):
        raise ValueError("Workspace contains active artifacts")
    if any(_overlap(workspace, p) for p in protected):
        raise ValueError("Workspace overlaps active audio")
    for root in roots:
        if any(_overlap(root, p) for p in [*protected, artifacts, workspace]):
            raise ValueError(f"External source overlaps protected path: {root}")
    for path in (artifacts / "external-registry").glob("*.json"):
        other = read_json(path)
        sibling = Path(other["workspace"]).resolve()
        if sibling != workspace and any(
            _overlap(a, b)
            for a in [workspace, *roots]
            for b in [sibling, *map(Path, other["roots"])]
        ):
            raise ValueError(f"Overlapping dataset workspace or audio: {sibling}")


def check_active(config, records):
    by_id = {r.recording_id for r in records}
    hashes = {r.content_hash for r in records}
    if hashes & load_reference_hashes(config.artifacts):
        raise ValueError("Dataset overlaps reference audio")
    path = config.artifacts / "catalog.sqlite"
    if path.is_file():
        with Catalog(path, read_only=True) as catalog:
            for rid, sha in catalog.connection.execute(
                "SELECT recording_id,content_hash FROM recordings"
            ):
                if rid in by_id or sha in hashes:
                    raise ValueError(f"Dataset overlaps active recording {rid}")
    for receipt in (config.artifacts / "seeds").glob("*/receipt.json"):
        if any(t["recording_id"] in by_id for t in read_json(receipt).get("templates", [])):
            raise ValueError("Dataset overlaps template recordings")


def register(config, workspace, options):
    sources = collect_sources(options, None, ZoneInfo(options.timezone), [])
    if not sources:
        raise ValueError("No external audio found")
    roots = sorted(
        {p.resolve() for p in options.audio_dir or ()} or {s.recording.path.parent for s in sources}
    )
    check_paths(config, workspace, roots)
    check_active(config, [s.recording for s in sources])
    items = []
    for s in sources:
        r = s.recording
        index = next((i for i, p in enumerate(roots) if r.path.is_relative_to(p)), None)
        if index is None:
            raise ValueError(f"Source outside dataset roots: {r.path}")
        items.append(
            dict(
                id=r.recording_id,
                root=index,
                path=str(r.path.relative_to(roots[index])),
                sha=r.content_hash,
                rate=r.sample_rate,
                frames=r.frames,
                site=s.site,
                start=s.start.isoformat() if s.start else None,
            )
        )
    items.sort(key=lambda item: item["id"])
    workspace.mkdir(parents=True, exist_ok=True)
    db = inside(workspace, "dataset.sqlite")
    if not db.exists() and any(workspace.iterdir()):
        raise ValueError("Register in an empty workspace")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS inventory (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), uuid TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS matrices (
                config TEXT, recording TEXT, binding TEXT, PRIMARY KEY(config,recording));
            CREATE TABLE IF NOT EXISTS mappings (
                config TEXT, recording TEXT, position INTEGER, window TEXT,
                PRIMARY KEY(config,recording,position), UNIQUE(config,window));
        """)
        old = conn.execute("SELECT uuid,data FROM inventory").fetchone()
        uid = old[0] if old else str(uuid4())
        if old and [i["id"] for i in json.loads(old[1])["items"]] != [i["id"] for i in items]:
            raise ValueError("Changed recording membership requires a separate dataset workspace")
        data = dict(roots=list(map(str, roots)), items=items)
        conn.execute("INSERT OR REPLACE INTO inventory VALUES(1,?,?)", (uid, json.dumps(data)))
        write_json(
            config.artifacts / "external-registry" / f"{uid}.json",
            dict(
                workspace=str(workspace.resolve()),
                roots=data["roots"],
                hashes=[r["sha"] for r in items],
                inventory=digest(data),
            ),
        )
    return uid


def inventory(config, workspace, zone=None):
    db = inside(workspace, "dataset.sqlite")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        uid, data = conn.execute("SELECT uuid,data FROM inventory").fetchone()
    data = json.loads(data)
    registry = read_json(inside(config.artifacts / "external-registry", f"{uid}.json"))
    if registry["workspace"] != str(workspace.resolve()) or registry["inventory"] != digest(data):
        raise ValueError("Dataset identity mismatch")
    roots = [Path(root).resolve() for root in data["roots"]]
    check_paths(config, workspace, roots)
    sources = []
    for item in data["items"]:
        path = inside(roots[item["root"]], item["path"])
        r = RecordingRecord(item["id"], path, item["sha"], item["rate"], item["frames"])
        sources.append(_source(r, zone or ZoneInfo("UTC"), site=item["site"], start=item["start"]))
    check_active(config, [s.recording for s in sources])
    return uid, sources


def _binding(path, r, config_id, windows):
    return digest([config_id, r.content_hash, file_hash(path), [w.window_id for w in windows]])


def populate(config, workspace, model_run):
    from .bacpipe_adapter import BacpipePerch

    _, sources = inventory(config, workspace)
    if (model_run / "benchmark.json").is_file():
        manifest = read_json(model_run / "benchmark.json")
        candidates = sorted((model_run / "mlp").glob("seed-*/fold-*/model.json"))
        if not candidates or not (model_run / "metrics.json").is_file():
            raise ValueError("A completed experiment is required")
        model = read_json(candidates[0])
        if model["embedding_config_id"] != manifest["embedding_config"]:
            raise ValueError("Experiment configuration mismatch")
    else:
        model = read_json(model_run / "model.json")
    rows = cached_rows(
        workspace,
        sources,
        model["embedding_config_id"],
        model["embedding_dimension"],
        generate=lambda: BacpipePerch(config.artifacts, device=config.device),
    )
    return len(rows)


def _validate(array, n, dimension):
    if (
        array.shape != (n, dimension)
        or not np.issubdtype(array.dtype, np.floating)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Invalid external embedding matrix")


def cached_rows(workspace, sources, config_id, dimension, *, generate=None):
    """Preflight every row before scoring. Only explicit cache population gets a backend."""
    if not config_id or not config_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid embedding configuration")
    db = inside(workspace, "dataset.sqlite")
    mode = "ro" if generate is None else "rw"
    rows = {}
    failures = []
    backend = None
    with closing(sqlite3.connect(db.as_uri() + f"?mode={mode}", uri=True)) as conn:
        for source in sources:
            r = source.recording
            rid = r.recording_id
            path = inside(workspace, "embeddings", "perch_v2", config_id, rid + ".npy")
            windows = recording_windows(r)
            expected = [(i, w.window_id) for i, w in enumerate(windows)]
            key = (config_id, rid)
            found = conn.execute(
                "SELECT binding FROM matrices WHERE config=? AND recording=?", key
            ).fetchone()
            actual = conn.execute(
                "SELECT position,window FROM mappings WHERE config=? AND recording=? ORDER BY position",
                key,
            ).fetchall()
            try:
                if (
                    not found
                    or actual != expected
                    or found[0] != _binding(path, r, config_id, windows)
                ):
                    raise ValueError("missing or mismatched matrix or row mapping")
                _validate(np.load(path, allow_pickle=False), len(windows), dimension)
            except (OSError, ValueError) as error:
                if generate is None:
                    failures.append(f"{rid}: {error}")
                    continue
                if file_hash(r.path) != r.content_hash:
                    raise ValueError(f"Source changed: {r.path}")
                verify_frames = backend is None
                backend = backend or generate()
                if backend.config_id != config_id:
                    raise ValueError("Incompatible embedding backend")
                frames = backend.prepare_audio(r.path)
                if len(frames) != len(windows):
                    raise ValueError("Frame count mismatch")
                array = np.asarray(backend.embed_frames(frames), dtype=np.float32)
                _validate(array, len(windows), dimension)
                if verify_frames:
                    for i in sorted({0, len(windows) - 1}):
                        if not np.allclose(
                            array[i],
                            backend.embed_frames(frames[i : i + 1])[0],
                            rtol=1e-3,
                            atol=1e-4,
                        ):
                            raise ValueError("Independent frame alignment check failed")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{uuid4().hex}.npy")
                np.save(tmp, array, allow_pickle=False)
                _validate(np.load(tmp, allow_pickle=False), len(windows), dimension)
                binding = _binding(tmp, r, config_id, windows)
                with conn:
                    tmp.replace(path)
                    conn.execute("DELETE FROM mappings WHERE config=? AND recording=?", key)
                    conn.executemany(
                        "INSERT INTO mappings VALUES(?,?,?,?)", [(*key, i, w) for i, w in expected]
                    )
                    conn.execute("INSERT OR REPLACE INTO matrices VALUES(?,?,?)", (*key, binding))
            rows[rid] = [EmbeddingRow(w, rid, config_id, path, i) for i, w in expected]
    if failures:
        raise ValueError(
            f"{len(failures)} incompatible external recordings: " + ", ".join(failures)
        )
    return rows
