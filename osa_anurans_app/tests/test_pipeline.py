"""Exercise the local workflow with real WAVs and a deterministic tiny backend."""

import builtins
import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
from osa_anurans_app.src.annotations import load_snapshot, save_snapshot
from osa_anurans_app.src.audio import SAMPLE_RATE, WINDOW_SAMPLES
from osa_anurans_app.src.catalog import Catalog
from osa_anurans_app.src.config import AppConfig, load_config
from osa_anurans_app.src.files import write_json
from osa_anurans_app.src.model.model import load_artifact
from osa_anurans_app.src.pipeline import (
    generate_candidates_local,
    import_local,
    refresh_annotations,
    train_local,
)
from osa_anurans_app.src.records import LabelCounts


class TinyBackend:
    """No neural runtime or cloud clients; infer directly from waveform means."""

    config_id = "test-perch-shaped-backend"
    metadata = {"model": "test-only", "window_samples": WINDOW_SAMPLES}

    def __init__(self, fail_if_called=False):
        self.fail_if_called = fail_if_called
        self.prepared = {}
        self.embed_calls = 0

    def prepare_audio(self, path):
        if self.fail_if_called:
            raise AssertionError("A completed recording should not be prepared again")
        audio, sample_rate = sf.read(path, dtype="float32")
        assert sample_rate == SAMPLE_RATE
        padding = (-len(audio)) % WINDOW_SAMPLES
        frames = np.pad(audio, (0, padding), mode="wrap").reshape(-1, WINDOW_SAMPLES)
        self.prepared[path.resolve()] = frames.copy()
        return frames

    def embed_frames(self, frames):
        if self.fail_if_called:
            raise AssertionError("A completed recording should not invoke inference again")
        self.embed_calls += 1
        means = frames.mean(axis=1)
        return np.stack([means, -means], axis=1).astype(np.float32)


@pytest.fixture
def local_config(tmp_path):
    root = tmp_path / "Grillos"
    root.mkdir()
    annotations = root / "annotations.csv"
    rows = []
    for recording in range(5):
        # Distinct bytes retain five recording identities. Every recording has
        # both classes, plus an unknown short tail requiring wrap padding.
        amplitude = np.float32(0.2 + recording * 0.02)
        audio = np.concatenate(
            [
                np.full(WINDOW_SAMPLES, amplitude, dtype=np.float32),
                np.full(WINDOW_SAMPLES, -amplitude, dtype=np.float32),
                np.linspace(-0.1, 0.1, SAMPLE_RATE * 2, dtype=np.float32),
            ]
        )
        relative = f"deployment/recording-{recording}.wav"
        path = root / relative
        path.parent.mkdir(exist_ok=True)
        sf.write(path, audio, SAMPLE_RATE, subtype="FLOAT")
        rows.extend(
            [
                {"audiofilename": relative, "start": 0, "end": 5, "label:species": "A"},
                {"audiofilename": relative, "start": 5, "end": 10, "label:species": "B"},
            ]
        )
    with annotations.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["audiofilename", "start", "end", "label:species"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return AppConfig(
        (root,),
        annotations,
        tmp_path / "artifacts",
        device="cpu",
        epochs=30,
        learning_rate=0.1,
        batch_size=4,
        cv_folds=0,
    )


def test_refresh_exports_present_votes_for_bacpipe(local_config, caplog, tmp_path):
    root = local_config.audio_roots[0]
    original = root / "deployment" / "recording-0.wav"
    uploaded = root / "deployment" / "deployment_20261121_080000.WAV"
    original.rename(uploaded)
    input_dir = root / "input"
    input_dir.mkdir()
    excluded = input_dir / "excluded.wav"
    (root / "deployment" / "recording-1.wav").rename(excluded)
    config = replace(local_config, annotations_csv=None)
    import_local(config, backend=TinyBackend())
    config = replace(config, audio_roots=(tmp_path / "other-root",))
    with Catalog(config.artifacts / "catalog.sqlite") as catalog:
        recording_id = next(row.recording_id for row in catalog.recordings() if row.path == uploaded)
        excluded_id = next(row.recording_id for row in catalog.recordings() if row.path == excluded)
        excluded_window_id = next(
            window.window_id for window in catalog.windows() if window.recording_id == excluded_id
        )
        window_id = next(
            window.window_id for window in catalog.windows()
            if window.recording_id == recording_id and window.start_seconds == 5
        )

    votes = [
        ("A", "present"), ("A", "present"), ("A", "absent"), ("B", "present"),
        ("C", "absent"), ("D", "present"), ("D", "absent"), ("E", "unsure"),
    ]
    answers = [
        {"window_id": window_id, "query_species_id": species, "response": response}
        for species, response in votes
    ]
    answers.append({"window_id": "missing", "query_species_id": "A", "response": "present"})
    answers.append({"window_id": excluded_window_id, "query_species_id": "A", "response": "present"})

    class BigQuery:
        def fetch_annotations(self):
            return answers

    snapshot = refresh_annotations(config, BigQuery())
    assert snapshot.parent == config.artifacts / "annotations"
    with (snapshot / "annotations.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        assert next(reader) == ["audiofilename", "start", "end", "label:species"]
        assert list(reader) == [
            ["deployment/deployment_20261121_080000.WAV", "5.0", "10.0", species]
            for species in ("A", "A", "B", "D")
        ]
    assert len(load_snapshot(snapshot)) == 7
    assert (snapshot / "answers.jsonl").read_text(encoding="utf-8").count("\n") == len(answers)
    assert "Omitted 1 present votes" in caplog.text

    answers.clear()
    empty = refresh_annotations(config, BigQuery())
    assert (empty / "annotations.csv").read_text(encoding="utf-8") == (
        "audiofilename,start,end,label:species\n"
    )


def prohibit_cloud_imports(monkeypatch):
    original_import = builtins.__import__

    def local_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise AssertionError(f"Local workflow attempted a cloud import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", local_import)


def test_audio_only_import_preserves_labels_and_adds_unknown_windows(local_config):
    snapshot = import_local(local_config, backend=TinyBackend())
    inbox = local_config.artifacts.parent / "inbox"
    inbox.mkdir()
    sf.write(inbox / "new.wav", np.full(WINDOW_SAMPLES, 0.45), SAMPLE_RATE, subtype="FLOAT")
    config = replace(local_config, audio_roots=(inbox,), annotations_csv=None)
    assert import_local(config, backend=TinyBackend(), limit_recordings=1) == snapshot
    assert len(load_snapshot(snapshot)) == 10
    latest = json.loads((config.artifacts / "latest.json").read_text())
    assert latest["snapshot"] == str(snapshot)
    with Catalog(config.artifacts / "catalog.sqlite") as catalog:
        assert len(catalog.windows()) == 16
        assert len(catalog.embedding_rows(TinyBackend.config_id)) == 16


def test_first_audio_only_import_does_not_create_presence_labels(local_config):
    config = replace(local_config, annotations_csv=None)
    assert import_local(config, backend=TinyBackend(), limit_recordings=1) is None
    latest = json.loads((config.artifacts / "latest.json").read_text())
    assert latest == {"config_id": TinyBackend.config_id}


def test_local_import_preserves_audio_embedding_alignment_and_reuses_cache(
    local_config, monkeypatch
):
    prohibit_cloud_imports(monkeypatch)
    backend = TinyBackend()
    snapshot = import_local(local_config, backend=backend)
    assert backend.embed_calls == 5
    assert len(load_snapshot(snapshot)) == 10

    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        windows = catalog.windows()
        rows = catalog.embedding_rows(backend.config_id)
        recordings = {recording.recording_id: recording for recording in catalog.recordings()}
        assert len(windows) == len(rows) == 15
        assert len(catalog.pending_windows()) == 15  # Local import must not upload anything.
        assert all(not hasattr(window, "audio_gcs_uri") for window in windows)
        window_by_id = {window.window_id: window for window in windows}
        identities = {window.window_id for window in windows}

        for row in rows:
            window = window_by_id[row.window_id]
            recording = recordings[row.recording_id]
            expected_frame = backend.prepared[recording.path][row.row_index]
            audio_path = catalog.audio_path(window.window_id)
            actual, sample_rate = sf.read(audio_path, dtype="float32")
            assert sample_rate == SAMPLE_RATE
            assert len(actual) == WINDOW_SAMPLES
            assert np.array_equal(actual, expected_frame)
            embeddings = np.load(row.path, allow_pickle=False)
            assert np.array_equal(
                embeddings[row.row_index],
                np.array(
                    [
                        expected_frame.mean(),
                        -expected_frame.mean(),
                    ],
                    dtype=np.float32,
                ),
            )
            assert window.start_sample == row.row_index * WINDOW_SAMPLES
            assert window.end_sample - window.start_sample == WINDOW_SAMPLES

    # A new snapshot is written, but no waveform preparation/model invocation
    # occurs, and IDs and consensus remain identical.
    cached = TinyBackend(fail_if_called=True)
    second_snapshot = import_local(local_config, backend=cached)
    assert second_snapshot != snapshot
    assert load_snapshot(second_snapshot) == load_snapshot(snapshot)
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        assert {window.window_id for window in catalog.windows()} == identities
        assert len(catalog.embedding_rows(backend.config_id)) == 15
    latest = json.loads((local_config.artifacts / "latest.json").read_text())
    assert latest["snapshot"] == str(second_snapshot)


def import_binary_labels(config):
    snapshot = import_local(config, backend=TinyBackend())
    labels = load_snapshot(snapshot)
    # This fixture explicitly assesses both species on each of its labeled windows.
    return labels + [
        LabelCounts(label.window_id, "B" if label.species_id == "A" else "A", absent=1)
        for label in labels
    ]


def test_local_training_reloads_probe_and_covers_every_window_species(
    local_config, monkeypatch, caplog
):
    prohibit_cloud_imports(monkeypatch)
    labels = import_binary_labels(local_config)
    c_labels = [replace(label, species_id="C") for label in labels if label.species_id == "A"]
    labels += c_labels[1:]
    snapshot = save_snapshot(local_config.artifacts / "binary-labels", labels, "test")
    trainer_logger = "osa_anurans_app.src.model.multilabel_train"
    with caplog.at_level("INFO", logger=trainer_logger):
        run_dir = train_local(local_config, snapshot=snapshot)
    epoch_lines = [message for message in caplog.messages if message.startswith("Epoch [")]
    assert len(epoch_lines) == local_config.epochs
    assert all("Loss:" in line and "Accuracy:" in line for line in epoch_lines)
    assert any(message.startswith("Test set:") for message in caplog.messages)
    assert any("Precision" in message and "Specificity" in message for message in caplog.messages)
    artifact = load_artifact(run_dir)
    assert artifact.task == "multilabel"
    assert artifact.species_ids == ("A", "B", "C")
    probabilities = artifact.predict_probabilities(
        np.array([[0.2, -0.2], [-0.2, 0.2]], dtype=np.float32)
    )
    assert (probabilities > 0.5).tolist() == [[True, False, True], [False, True, False]]

    assert not (run_dir / "candidates.jsonl").exists()
    selection = generate_candidates_local(local_config, model_directory=run_dir, snapshot=snapshot)
    metadata = json.loads((selection / "candidates.json").read_text())
    candidates = [
        json.loads(line) for line in (selection / "candidates.jsonl").read_text().splitlines()
    ]
    assert metadata["local_only"] is True
    assert metadata["count"] == len(candidates) == 36
    assert len({row["candidate_id"] for row in candidates}) == len(candidates)
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        window_ids = {window.window_id for window in catalog.windows()}
    assert all(row["window_id"] in window_ids for row in candidates)
    assert all(0 <= row["score"] <= 1 for row in candidates)
    assert not (run_dir / "publish.json").exists()

    with (run_dir / "split.csv").open(newline="", encoding="utf-8") as handle:
        split = list(csv.DictReader(handle))
    assert len(split) == 29  # The missing species C target and unknown tails were masked.
    assert not any(
        row["window_id"] == c_labels[0].window_id and row["species_id"] == "C" for row in split
    )
    train_recordings = {row["recording_id"] for row in split if row["partition"] == "train"}
    test_recordings = {row["recording_id"] for row in split if row["partition"] == "test"}
    assert len(train_recordings) == 4
    assert len(test_recordings) == 1
    assert train_recordings.isdisjoint(test_recordings)
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        held_out_windows = {
            w.window_id for w in catalog.windows() if w.recording_id in test_recordings
        }
    assert not held_out_windows.intersection(row["window_id"] for row in candidates)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["train"]["known_pairs"] + metrics["test"]["known_pairs"] == 29
    assert metrics["test"]["accuracy"] == 1
    assert not (run_dir / "candidates.jsonl").exists()
    assert metadata["model_directory"] == str(run_dir.resolve())


def test_multilabel_cv_exports_grouped_scores_and_saves_thresholds(local_config, monkeypatch):
    from osa_anurans_app.src.model import multilabel_train

    labels = import_binary_labels(local_config)
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        rows = catalog.embedding_rows(TinyBackend.config_id)
    known = {label.window_id for label in labels}
    unknown_window = next(row.window_id for row in rows if row.window_id not in known)
    labels += [
        LabelCounts(unknown_window, "A"),
        LabelCounts(rows[0].window_id, "RARE", present=1),
        LabelCounts(rows[1].window_id, "RARE", absent=1),
    ]
    snapshot = save_snapshot(local_config.artifacts / "cv-labels", labels, "test")
    config = replace(local_config, cv_folds=5, epochs=8)
    fitted_recordings = []
    fit_probe = multilabel_train._fit_probe

    def record_fit(data, config, device):
        fitted_recordings.append({row.recording_id for row in data.rows})
        return fit_probe(data, config, device)

    monkeypatch.setattr(multilabel_train, "_fit_probe", record_fit)
    run = train_local(config, snapshot=snapshot)
    artifact = load_artifact(run)
    summary = json.loads((run / "cv_summary.json").read_text())
    scores = np.load(run / "cv_pred_probs.npy")
    targets = np.load(run / "cv_targets.npy")
    with (run / "cv_examples.csv").open(newline="", encoding="utf-8") as handle:
        examples = list(csv.DictReader(handle))
    with (run / "split.csv").open(newline="", encoding="utf-8") as handle:
        held_out = {row["recording_id"] for row in csv.DictReader(handle) if row["partition"] == "test"}

    assert summary["requested_folds"] == 5
    assert summary["actual_folds"] == 4
    assert scores.shape == targets.shape == (len(examples), len(artifact.species_ids))
    folds_by_recording = {}
    for row in examples:
        recording, fold = row["recording_id"], row["validation_fold"]
        assert recording not in held_out and fold
        assert folds_by_recording.setdefault(recording, fold) == fold
        assert recording not in fitted_recordings[int(fold) - 1]
    assert len(fitted_recordings) == summary["actual_folds"] + 1
    assert not held_out.intersection(fitted_recordings[-1])
    assert len({row["window_id"] for row in examples}) == len(examples)
    unknown = next(i for i, row in enumerate(examples) if row["window_id"] == unknown_window)
    assert targets[unknown].tolist() == [-1, -1, -1]
    assert np.isfinite(scores[unknown, :2]).all()
    assert np.isnan(scores[unknown, 2])
    with (run / "cv_binary_predictions.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "window_id", "recording_id", "validation_fold", "start_seconds",
            "source_path", "filename", *artifact.species_ids,
        ]
        binary = list(reader)
    assert len(binary) == len(examples)
    for row, example, probabilities in zip(binary, examples, scores, strict=True):
        assert all(row[key] == value for key, value in example.items())
        assert row["filename"] and float(row["start_seconds"]) >= 0
        for species_id, probability in zip(artifact.species_ids, probabilities, strict=True):
            expected = (
                str(int(float(probability) >= artifact.thresholds[species_id]))
                if np.isfinite(probability) else ""
            )
            assert row[species_id] == expected
    assert summary["thresholds"]["RARE"]["method"] == "insufficient_positive_or_negative_recordings"
    assert summary["thresholds"]["A"]["method"] == "oof_max_f1"
    assert artifact.thresholds["RARE"] == 0.5
    assert artifact.thresholds["A"] == summary["thresholds"]["A"]["threshold"]
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["test"]["per_class"]["A"]["threshold"] == artifact.thresholds["A"]


def test_inference_exports_external_audio_without_registering_it(local_config, monkeypatch):
    from osa_anurans_app.src import inference
    from osa_anurans_app.src.audio import identify_recording

    labels = import_binary_labels(local_config)
    snapshot = save_snapshot(local_config.artifacts / "binary-labels", labels, "test")
    model_run = train_local(replace(local_config, epochs=2), snapshot=snapshot)
    catalog_path = local_config.artifacts / "catalog.sqlite"
    with Catalog(catalog_path, read_only=True) as catalog:
        recorded = catalog.recordings()[0]
    inputs = local_config.artifacts.parent / "external"
    inputs.mkdir()
    seen = inputs / "renamed.wav"
    seen.write_bytes(recorded.path.read_bytes())
    fresh = inputs / "SWIFT19_20261204_235958.wav"
    sf.write(fresh, np.full(7 * SAMPLE_RATE, 0.42, dtype=np.float32), SAMPLE_RATE)
    indexed_only = inputs / "recorder_20261204_120000.wav"
    sf.write(indexed_only, np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
    with Catalog(catalog_path) as catalog:
        catalog.add_recording(identify_recording(indexed_only))
    catalog_before = catalog_path.read_bytes()
    manifest = inputs / "manifest.csv"
    manifest.write_text(
        f"source_path,site_id,recording_start\n{seen.name},forest,\n{fresh.name},,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(inference, "BacpipePerch", lambda *_args, **_kwargs: TinyBackend())

    output = inference.run_inference(
        local_config, inference.InferenceOptions(manifest=manifest, model_run=model_run)
    )
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["scored_recordings"] == 1
    assert summary["excluded"][0]["recording_id"] == recorded.recording_id
    assert summary["cache_misses"] == 1
    assert catalog_path.read_bytes() == catalog_before
    rid = identify_recording(fresh).recording_id
    matrix = output / "embeddings" / "perch_v2" / TinyBackend.config_id / f"{rid}.npy"
    assert np.load(matrix).shape == (2, 2)
    with (output / "embedding_rows.csv").open(newline="", encoding="utf-8") as handle:
        mappings = list(csv.DictReader(handle))
    assert [row["row_index"] for row in mappings] == ["0", "1"]
    assert all(output / row["embedding_path"] == matrix for row in mappings)
    with (output / "clip_predictions.csv").open(newline="", encoding="utf-8") as handle:
        clips = list(csv.DictReader(handle))
    assert [row["clip_start"] for row in clips] == [
        "2026-12-04T23:59:58-06:00", "2026-12-05T00:00:03-06:00",
    ]
    assert [float(row["valid_audio_seconds"]) for row in clips] == [5, 2]
    for row in clips:
        assert row["site_id"] == "SWIFT19"
        for species, cutoff in summary["thresholds"].items():
            assert int(row[f"{species}_call"]) == (float(row[f"{species}_prob"]) >= cutoff)
    with (output / "calling_activity.csv").open(newline="", encoding="utf-8") as handle:
        hours = {
            (row["scope"], row["hour"]): row
            for row in csv.DictReader(handle) if row["species_id"] == "A"
        }
    for scope in ("site", "overall"):
        assert hours[scope, "0"]["scored_recordings"] == "0"
        assert hours[scope, "23"]["scored_recordings"] == "1"
        expected = int(any(row["A_call"] == "1" for row in clips))
        assert int(hours[scope, "23"]["positive_recordings"]) == expected
    assert sorted(path.name for path in (output / "graphs").iterdir()) == [
        "A.png", "B.png", "Overall.png",
    ]
    corpus = inference.run_inference(local_config, inference.InferenceOptions(catalog=True))
    corpus_summary = json.loads((corpus / "run_summary.json").read_text(encoding="utf-8"))
    exclusions = {row["recording_id"]: row["reason"] for row in corpus_summary["excluded"]}
    assert exclusions[identify_recording(indexed_only).recording_id] == "no_compatible_cached_embeddings"
    assert rid not in exclusions
    assert corpus_summary["scored_recordings"] == 0
    assert catalog_path.read_bytes() == catalog_before


def test_training_merges_expert_votes_and_freezes_tie_artifact(local_config):
    from pathlib import Path

    from osa_anurans_app.src.expert_queue import ExpertQueue
    from osa_anurans_app.src.pipeline import merge_annotations_local

    labels = import_binary_labels(local_config)
    windows = [label.window_id for label in labels if label.species_id == "A" and label.present]
    majority, tied, unsure = windows[:3]
    snapshot = save_snapshot(
        local_config.artifacts / "standard",
        labels,
        "test",
        raw_answers=[{
            "annotation_id": "ordinary-id",
            "window_id": majority,
            "query_species_id": "A",
            "response": "present",
            "annotator_id": "eoin-template-seed",
        }],
    )
    queue = ExpertQueue(local_config.artifacts)
    report_id = "20261126T120000Z-0123abcd"
    report = queue.reports / report_id
    report.mkdir(parents=True)
    write_json(report / "summary.json", {})
    with (report / "suggestions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window_id", "species_id"])
        writer.writerows((window, "A") for window in windows[:3])

    def save(index, window, response):
        queue.save({
            "report_id": report_id,
            "window_id": window,
            "expert_name": f"Expert {index}",
            "submission_id": f"{index:032x}",
            "answers": {"A": response},
        })

    save(1, majority, "absent")
    save(2, majority, "absent")
    save(3, majority, "present")
    save(4, tied, "absent")
    save(5, tied, "present")
    save(6, unsure, "unsure")
    run = train_local(replace(local_config, epochs=1), snapshot=snapshot)
    selected = Path(json.loads((run / "annotations.json").read_text())["snapshot"])
    effective = {(label.window_id, label.species_id): label.response for label in load_snapshot(selected)}
    assert [effective[window, "A"] for window in windows[:3]] == ["absent", None, None]
    assert effective[majority, "B"] == "absent"
    assert load_snapshot(snapshot) == sorted(labels, key=lambda label: (label.window_id, label.species_id))
    with (selected / "expert_ties.csv").open(newline="", encoding="utf-8") as handle:
        assert {row["window_id"]: row["reason"] for row in csv.DictReader(handle)} == {
            tied: "tie", unsure: "unsure_only",
        }
    with (run / "split.csv").open(newline="", encoding="utf-8") as handle:
        targets = {row["window_id"]: row["target"] for row in csv.DictReader(handle)
                   if row["species_id"] == "A"}
    assert targets[majority] == "absent"
    assert tied not in targets and unsure not in targets
    answers = list(map(json.loads, (selected / "answers.jsonl").read_text().splitlines()))
    assert answers[0]["annotation_id"] == "ordinary-id"
    assert answers[0]["annotator_id"] == "eoin-template-seed"
    assert answers[0]["provenance_title"] == "standard_annotation"
    assert len({row["annotation_id"] for row in answers}) == len(answers) == 7
    assert all(row["provenance_title"] == "expert_review" for row in answers[1:])

    save(7, tied, "present")
    assert merge_annotations_local(local_config, snapshot=selected) == selected
    rebuilt = merge_annotations_local(local_config, snapshot=snapshot)
    rebuilt_answers = list(map(json.loads, (rebuilt / "answers.jsonl").read_text().splitlines()))
    assert rebuilt_answers[:-1] == answers
    assert next(label for label in load_snapshot(rebuilt) if label.window_id == tied
                and label.species_id == "A").response == "present"


def test_generation_reuses_legacy_model_split_with_current_labels(local_config, monkeypatch):
    from pathlib import Path

    import_local(local_config, backend=TinyBackend())
    model = train_local(local_config, single_label=True)
    with (model / "split.csv").open(newline="", encoding="utf-8") as handle:
        held_out = {
            row["recording_id"] for row in csv.DictReader(handle) if row["partition"] == "test"
        }
    # Old runs only saved the snapshot path here. Their split.csv remains authoritative.
    context = json.loads((model / "annotations.json").read_text())
    (model / "annotations.json").write_text(json.dumps({"snapshot": context["snapshot"]}))
    labels = load_snapshot(Path(context["snapshot"]))
    excluded = {(label.window_id, label.species_id) for label in labels if label.species_id == "A"}
    snapshot = save_snapshot(
        local_config.artifacts / "updated-labels",
        labels,
        "bigquery",
        raw_answers=[
            {
                "window_id": window,
                "query_species_id": species,
                "response": "present",
                "annotator_id": "new-species",
            }
            for window, species in excluded
        ],
    )
    write_json(
        local_config.artifacts / "latest.json",
        {
            "config_id": TinyBackend.config_id,
            "snapshot": str(snapshot),
        },
    )
    monkeypatch.setattr(
        "osa_anurans_app.src.model.train.train_classifier",
        lambda *args, **kwargs: pytest.fail("Generation must not train"),
    )
    selection = generate_candidates_local(replace(local_config, seed=999, test_fraction=0.4))
    metadata = json.loads((selection / "candidates.json").read_text())
    assert metadata["model_directory"] == str(model.resolve())
    assert json.loads((selection / "annotations.json").read_text())["snapshot"] == str(
        snapshot.resolve()
    )
    candidates = [
        json.loads(line) for line in (selection / "candidates.jsonl").read_text().splitlines()
    ]
    assert not excluded.intersection(
        (row["window_id"], row["query_species_id"]) for row in candidates
    )
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        test_windows = {
            window.window_id for window in catalog.windows() if window.recording_id in held_out
        }
    assert not test_windows.intersection(row["window_id"] for row in candidates)


def test_generation_creates_new_selections_and_leaves_models_and_old_queues_unchanged(local_config):
    import_local(local_config, backend=TinyBackend())
    model = train_local(local_config, single_label=True)
    weights = (model / "model.pt").read_bytes()
    first = generate_candidates_local(replace(local_config, candidates_per_species=2))
    original = (first / "candidates.jsonl").read_bytes()
    second = generate_candidates_local(replace(local_config, candidates_per_species=3))
    assert len({model, first, second}) == 3
    assert json.loads((first / "candidates.json").read_text())["count"] == 4
    assert json.loads((second / "candidates.json").read_text())["count"] == 6
    assert (first / "candidates.jsonl").read_bytes() == original
    assert (model / "model.pt").read_bytes() == weights
    assert not (model / "candidates.json").exists()


def test_generation_rejects_explicit_incompatible_model_before_saving_candidates(local_config):
    import_local(local_config, backend=TinyBackend())
    model = train_local(local_config, single_label=True)
    before = set((local_config.artifacts / "runs").iterdir())
    with pytest.raises(ValueError, match="embedding configuration does not match"):
        generate_candidates_local(local_config, model_directory=model, config_id="different-model")
    assert set((local_config.artifacts / "runs").iterdir()) == before


@pytest.mark.parametrize("annotator_id", ["new-species", "eoin-template-seed"])
def test_training_excludes_reference_pairs_from_snapshot_provenance(local_config, annotator_id):
    labels = import_binary_labels(local_config)
    references = {
        (label.window_id, label.species_id) for label in labels if label.species_id == "A"
    }
    answers = [
        {
            "window_id": window,
            "query_species_id": species,
            "annotator_id": annotator_id,
            "response": "present",
        }
        for window, species in references
    ]
    snapshot = save_snapshot(
        local_config.artifacts / "references", labels, "bigquery", raw_answers=answers
    )
    local_config = replace(local_config, cv_folds=3)
    run = train_local(local_config, snapshot=snapshot)
    with (run / "cv_examples.csv").open(newline="", encoding="utf-8") as handle:
        cv_windows = {row["window_id"] for row in csv.DictReader(handle)}
    with (run / "cv_binary_predictions.csv").open(newline="", encoding="utf-8") as handle:
        exported = {row["window_id"] for row in csv.DictReader(handle)}
    seed_windows = {window for window, _ in references}
    assert cv_windows & seed_windows
    assert exported == cv_windows - seed_windows
    run = generate_candidates_local(local_config, model_directory=run, snapshot=snapshot)
    candidates = [json.loads(line) for line in (run / "candidates.jsonl").read_text().splitlines()]
    actual = {(row["window_id"], row["query_species_id"]) for row in candidates}
    assert not actual.intersection(references)
    ordinary = {(label.window_id, label.species_id) for label in labels if label.species_id == "B"}
    assert actual.intersection(ordinary)
    assert (
        json.loads((run / "candidate-selection.json").read_text())["species"]["A"][
            "positive_windows"
        ]
        > 0
    )


@pytest.mark.parametrize("explicit_manifest", [False, True])
def test_loaded_config_trains_and_saves_manifest_path(local_config, explicit_manifest):
    config_path = local_config.artifacts.parent / "loaded.toml"
    manifest_setting = "species_manifest = 'inputs/custom.json'\n" if explicit_manifest else ""
    config_path.write_text(
        "[paths]\n"
        f"audio_roots = {json.dumps([path.as_posix() for path in local_config.audio_roots])}\n"
        f"annotations_csv = {json.dumps(local_config.annotations_csv.as_posix())}\n"
        f"artifacts = {json.dumps(local_config.artifacts.as_posix())}\n"
        f"{manifest_setting}"
        "[training]\nepochs = 1\nbatch_size = 4\ndevice = 'cpu'\n"
    )
    config = load_config(config_path)
    import_local(config, backend=TinyBackend())
    directory = train_local(config, single_label=True)
    saved = json.loads((directory / "config.json").read_text())
    assert saved["species_manifest"] == str(config.species_manifest)
    assert saved["artifacts"] == str(config.artifacts)
    assert load_artifact(directory).species_ids == ("A", "B")
    assert not (directory / "candidates.json").exists()


def test_failed_alignment_does_not_publish_partial_catalog_or_latest_snapshot(
    local_config, monkeypatch
):
    prohibit_cloud_imports(monkeypatch)

    class MisalignedBackend(TinyBackend):
        def embed_frames(self, frames):
            return super().embed_frames(frames)[:-1]

    with pytest.raises(ValueError, match="Embedding/window alignment mismatch"):
        import_local(local_config, backend=MisalignedBackend())
    assert not (local_config.artifacts / "latest.json").exists()
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        assert catalog.windows() == []
        assert catalog.embedding_rows(TinyBackend.config_id) == []
    reports = list((local_config.artifacts / "imports").glob("*/import.json"))
    report = json.loads(reports[0].read_text())
    assert "alignment mismatch" in report["failures"][0]["error"]

    backend = TinyBackend()
    snapshot = import_local(local_config, backend=backend)
    assert backend.embed_calls == 5
    assert len(load_snapshot(snapshot)) == 10


def test_training_uses_configured_candidate_limit(local_config):
    config = replace(local_config, candidates_per_species=2)
    import_local(config, backend=TinyBackend())
    model_directory = train_local(config, single_label=True)
    run_dir = generate_candidates_local(config, model_directory=model_directory)
    metadata = json.loads((run_dir / "candidates.json").read_text())
    candidates = [
        json.loads(line) for line in (run_dir / "candidates.jsonl").read_text().splitlines()
    ]
    assert metadata["candidates_per_species"] == 2
    assert metadata["window_count"] == 15  # Full local pool remains available.
    assert metadata["count"] == len(candidates) == 4
    for species in ("A", "B"):
        assert sum(row["query_species_id"] == species for row in candidates) == 2


def test_missing_local_window_audio_triggers_only_affected_recording_rebuild(
    local_config, monkeypatch
):
    prohibit_cloud_imports(monkeypatch)
    import_local(local_config, backend=TinyBackend())
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        missing = catalog.audio_path(catalog.windows()[0].window_id)
    missing.unlink()

    backend = TinyBackend()
    import_local(local_config, backend=backend)
    assert backend.embed_calls == 1
    assert missing.is_file()


@pytest.mark.parametrize(
    "corruption",
    ["empty-wav", "short-wav", "empty-embedding", "row-index", "row-path", "row-swap"],
)
def test_invalid_cached_artifact_rebuilds_only_affected_recording(
    local_config, monkeypatch, corruption
):
    prohibit_cloud_imports(monkeypatch)
    import_local(local_config, backend=TinyBackend())
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        row = catalog.embedding_rows(TinyBackend.config_id)[0]
        audio = catalog.audio_path(row.window_id)
        if corruption in {"row-index", "row-path"}:
            other = catalog.embedding_rows(TinyBackend.config_id)[1]
            column, value = (
                ("row_index", 99)
                if corruption == "row-index"
                else ("path", str(local_config.artifacts / "missing.npy"))
            )
            with catalog.connection:
                catalog.connection.execute(
                    f"UPDATE window_embeddings SET {column}=? WHERE window_id=?",
                    (value, other.window_id),
                )
        elif corruption == "row-swap":
            other = catalog.embedding_rows(TinyBackend.config_id)[1]
            with catalog.connection:
                for window_id, index in [
                    (row.window_id, 99),
                    (other.window_id, 0),
                    (row.window_id, 1),
                ]:
                    catalog.connection.execute(
                        "UPDATE window_embeddings SET row_index=? WHERE window_id=?",
                        (index, window_id),
                    )
    if corruption == "empty-wav":
        audio.write_bytes(b"")
    elif corruption == "short-wav":
        sf.write(audio, np.zeros(100), SAMPLE_RATE, subtype="FLOAT")
    elif corruption == "empty-embedding":
        count = len(np.load(row.path))
        np.save(row.path, np.empty((count, 0), dtype=np.float32))
    backend = TinyBackend()
    import_local(local_config, backend=backend)
    assert backend.embed_calls == 1
    assert sf.info(audio).frames == WINDOW_SAMPLES
    assert np.load(row.path).shape[1] == 2
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        repaired = [
            item
            for item in catalog.embedding_rows(TinyBackend.config_id)
            if item.recording_id == row.recording_id
        ]
        assert [item.row_index for item in repaired] == [0, 1, 2]
        assert {item.path for item in repaired} == {row.path}


def test_import_accepts_whitespace_around_annotation_filenames(local_config):
    path = local_config.annotations_csv
    rows = list(csv.DictReader(path.read_text().splitlines()))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "audiofilename": f" {row['audiofilename']} "} for row in rows)
    snapshot = import_local(local_config, backend=TinyBackend())
    assert len(load_snapshot(snapshot)) == 10


@pytest.mark.parametrize("multi_positive", [False, True])
@pytest.mark.parametrize("train_first", [False, True])
def test_similarity_only_run_without_trainable_classifier(
    local_config, multi_positive, train_first
):
    from osa_anurans_app.src.annotations import save_snapshot
    from osa_anurans_app.src.records import LabelCounts

    import_local(local_config, backend=TinyBackend())
    with Catalog(local_config.artifacts / "catalog.sqlite") as catalog:
        row = catalog.embedding_rows(TinyBackend.config_id)[0]
    labels = [LabelCounts(row.window_id, "ONLY", 1)]
    if multi_positive:
        labels.append(LabelCounts(row.window_id, "SECOND", 1))
    snapshot = save_snapshot(local_config.artifacts / "similarity-labels", labels, "test")
    model = train_local(local_config, snapshot=snapshot) if train_first else None
    run = generate_candidates_local(local_config, model_directory=model, snapshot=snapshot)
    metadata = json.loads((run / "candidates.json").read_text())
    assert metadata["classifier_available"] is False
    assert metadata["count"] > 0
    assert not (run / "model.pt").exists()
    assert not (run / "publish.json").exists()
