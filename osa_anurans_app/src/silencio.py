"""Freeze a keyed five-second benchmark independently of model predictions."""

import csv
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

from .audio import file_hash, recording_windows
from .external_dataset import digest, inside, inventory, register
from .files import write_json
from .inference_inputs import InferenceOptions, read_json

ROOT = Path(r"F:\Acoustics\Silencio")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def labels(root, sources):
    taxonomy = root / "taxonomy_dict.csv"
    strong = root / "strong_labels.csv"
    names = {}
    for row in table(taxonomy):
        if row["Group"] != "ANU":
            continue
        code = row["Label"]
        if not code or code in names:
            raise ValueError(f"Ambiguous frog code {code}")
        names[code] = row["Identification"]
    if not names:
        raise ValueError("No frog taxonomy")
    by_name = {s.recording.path.name: s for s in sources}
    if len(by_name) != len(sources):
        raise ValueError("Duplicate recording filenames")
    events = defaultdict(lambda: defaultdict(list))
    ignored = Counter()
    seen = set()
    duplicates = []
    normalized = []
    frog_boxes = Counter()
    for line, row in enumerate(table(strong), 2):
        source = by_name.get(row["file_name"])
        try:
            start, end = Decimal(row["begin_time_s"]), Decimal(row["end_time_s"])
            if not source:
                raise ValueError("missing audio")
            r = source.recording
            if not 0 <= start * r.sample_rate < end * r.sample_rate <= r.frames:
                raise ValueError("invalid interval")
            if row["site"] != source.site:
                raise ValueError("site mismatch")
        except (ValueError, InvalidOperation) as exc:
            if row["group"] == "ANU":
                raise ValueError(f"{strong}:{line}: {exc}") from exc
            ignored[str(exc)] += 1
            continue
        if row["group"] != "ANU":
            continue
        if row.get("date") and (
            source.start is None
            or datetime.fromisoformat(row["date"])
            != source.start.astimezone(ZoneInfo("America/Bogota")).replace(tzinfo=None)
        ):
            raise ValueError(f"Recording time mismatch at line {line}")
        code = row["label"]
        frog_boxes[row["file_name"], code, start, end] += 1
        if code not in names:
            raise ValueError(f"Unknown frog code at line {line}: {code}")
        key = (r.recording_id, code, start, end)
        if key in seen:
            duplicates.append(line)
        seen.add(key)
        normalized.append(
            dict(line=line, recording_id=r.recording_id, code=code, start=str(start), end=str(end))
        )
        for w in recording_windows(r):
            if (
                start * r.sample_rate < min(w.end_sample, r.frames)
                and end * r.sample_rate > w.start_sample
            ):
                events[w.window_id][code].append(line)
    if not normalized:
        raise ValueError("Missing frog events")
    simplified = root / "annotations.csv"
    if simplified.is_file():
        check = Counter(
            (row["audiofilename"], row["label:species"], Decimal(row["start"]), Decimal(row["end"]))
            for row in table(simplified)
        )
        if check != frog_boxes:
            raise ValueError("annotations.csv disagrees with strong_labels.csv frog events")
    windows = {}
    for source in sources:
        r = source.recording
        for w in recording_windows(r):
            windows[w.window_id] = dict(
                recording_id=r.recording_id,
                site=source.site,
                start=w.start_sample,
                end=w.end_sample,
                rate=r.sample_rate,
                padded=w.end_sample > r.frames,
                events=dict(events[w.window_id]),
                targets={code: int(code in events[w.window_id]) for code in names},
            )
    return dict(
        dataset="ElSilencio",
        policy="exhaustive-positive-overlap-real-samples-v1",
        taxonomy=names,
        source_hashes={p.name: file_hash(p) for p in (taxonomy, strong)},
        windows=windows,
        events=normalized,
        duplicate_boxes=duplicates,
        ignored_non_frog_errors=dict(ignored),
        coverage={code: sum(w["targets"][code] for w in windows.values()) for code in names},
    )


def freeze(config, workspace, root=ROOT, *, check_release=True):
    options = InferenceOptions(audio_dir=[root / "audio"], timezone="America/Bogota")
    uid = register(config, workspace, options)
    _, sources = inventory(config, workspace)
    if check_release and (
        len(sources) != 770 or set(Counter(s.site for s in sources).values()) != {110}
    ):
        raise ValueError("Expected seven sites with 110 unique recordings each")
    data = labels(root, sources)
    data["uuid"] = uid
    version = digest(data)
    output = inside(workspace, "benchmarks", version, "manifest.json")
    if output.exists():
        if digest(read_json(output)) != version:
            raise ValueError("Modified benchmark manifest")
    else:
        write_json(output, data)
    print(
        f"{len(sources)} recordings, {len(data['windows'])} windows, positives {data['coverage']}"
    )
    print("Non-frog exclusions:", data["ignored_non_frog_errors"])
    return output.parent
