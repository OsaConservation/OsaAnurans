import json
import sqlite3

import numpy as np
import pytest
import soundfile as sf
from osa_anurans_app.src.audio import identify_recording
from osa_anurans_app.src.catalog import Catalog
from osa_anurans_app.src.config import AppConfig
from osa_anurans_app.src.external_dataset import cached_rows, inventory
from osa_anurans_app.src.inference_inputs import read_json
from osa_anurans_app.src.model import probe_experiments as experiments
from osa_anurans_app.src.model.multilabel import build_multilabel_dataset
from osa_anurans_app.src.records import EmbeddingRow, LabelCounts
from osa_anurans_app.src.silencio import freeze


class Backend:
    config_id = "config"

    def prepare_audio(self, path):
        return np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]) * (
            1 if path.name.startswith("H1") else -1
        )

    def embed_frames(self, frames):
        return frames


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "field"
    audio = root / "audio"
    audio.mkdir(parents=True)
    for site in ("H1", "H2"):
        sf.write(audio / f"{site}_20230423_171500.WAV", np.full(12000, 0.1 * int(site[1])), 1000)
    (root / "taxonomy_dict.csv").write_text(
        "Label,Group,Identification\nDENEBR,ANU,Dendropsophus ebbrecatus\n"
    )
    (root / "strong_labels.csv").write_text(
        "file_name,site,group,label,begin_time_s,end_time_s,date\n"
        "H1_20230423_171500.WAV,H1,ANU,DENEBR,4.9,5.1,2023-04-23 17:15:00\n"
        "H1_20230423_171500.WAV,H1,ANU,DENEBR,1,5\n"
        "H2_20230423_171500.WAV,H2,ANU,DENEBR,11,12\n"
    )
    config = AppConfig((), None, tmp_path / "outputs", cv_folds=2, device="cpu")
    workspace = config.artifacts / "inference-datasets" / "ElSilencio"
    version = freeze(config, workspace, root, check_release=False)
    return config, workspace, version


def test_isolation_and_corruption(fixture):
    config, w, v = fixture
    uid, sources = inventory(config, w)
    data = read_json(v / "manifest.json")
    assert data["coverage"] == {"DENEBR": 3}
    assert data["uuid"] == uid
    assert sorted(x["targets"]["DENEBR"] for x in data["windows"].values() if x["padded"]) == [0, 1]
    assert not (config.artifacts / "catalog.sqlite").exists()
    copied = config.artifacts / "copy.wav"
    copied.write_bytes(sources[0].recording.path.read_bytes())
    with Catalog(config.artifacts / "catalog.sqlite") as catalog:
        with pytest.raises(ValueError, match="Protected"):
            catalog.add_recording(identify_recording(copied))
        assert not catalog.recordings()
    with pytest.raises(ValueError, match="incompatible"):
        cached_rows(w, sources, "config", 2)
    groups = cached_rows(w, sources, "config", 2, generate=Backend)
    assert cached_rows(w, sources[::-1], "config", 2, generate=lambda: pytest.fail()) == groups
    first, second = [rows[0].path for rows in groups.values()]
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="mismatched"):
        cached_rows(w, sources, "config", 2)
    cached_rows(w, sources, "config", 2, generate=Backend)
    with sqlite3.connect(w / "dataset.sqlite") as db:
        db.execute("UPDATE mappings SET position=9 WHERE position=0")
    with pytest.raises(ValueError, match="mismatched"):
        cached_rows(w, sources, "config", 2)


def test_dual_evaluation(fixture, monkeypatch):
    config, w, v = fixture
    _, sources = inventory(config, w)
    cached_rows(w, sources, "config", 2, generate=Backend)
    vectors = np.array([[1, 0], [-1, 0]] * 10, dtype=np.float32)
    path = config.artifacts / "osa.npy"
    np.save(path, vectors)
    rows = [EmbeddingRow(str(i), f"r{i}", "config", path, i) for i in range(20)]
    labels = [
        LabelCounts(row.window_id, "DENEBR", present=1 - i % 2, absent=i % 2)
        for i, row in enumerate(rows)
    ]
    dataset = build_multilabel_dataset(rows, labels, config_id="config", snapshot=config.artifacts)
    monkeypatch.setattr(experiments, "load_multilabel_local", lambda *args, **kwargs: dataset)
    monkeypatch.setitem(experiments.SCHEDULE, "epochs", 1)
    monkeypatch.setattr(Catalog, "embedding_rows", lambda self, key: rows[::-1])
    with Catalog(config.artifacts / "catalog.sqlite"):
        pass
    from osa_anurans_app.src import cli

    cli.execute(cli.parser().parse_args(["probe-experiments"]),config)
    (exp,) = (config.artifacts/"probe-experiments").iterdir()
    (output,) = (w/"runs").glob("*/evaluation")
    report = read_json(output.parent/"run_summary.json")
    assert report["experiment"] == str(exp.resolve())
    assert report["benchmark"] == v.name
    from osa_anurans_app.src.audio import file_hash
    assert report["experiment_hashes"]["selection.json"] == file_hash(exp/"selection.json")
    assert len(read_json(output / "models" / "hashes.json")) == 21
    for panel in ["Osa", "ElSilencio"]:
        assert len(list((output / panel).glob("*.npz"))) == 21
        assert (
            len(
                json.loads((output / panel / "metrics.json").read_text(encoding="utf-8"))["ranking"]
            )
            == 7
        )
        assert (output / panel / "overall-metrics.png").is_file()
    assert "ebraccatus" in (output / "crosswalk.csv").read_text()
    assert not (config.artifacts / "latest.json").exists()
    for file in (output / "models").glob("*/*/pu_pool.json"):
        assert set(read_json(file)).isdisjoint(read_json(v / "manifest.json")["windows"])
    metadata = read_json(output / "models" / "mlp" / "seed-42" / "evaluation.json")
    assert metadata["thresholds"]["DENEBR"]["method"] == "oof_max_f1"
    assert read_json(output.parent / "run_summary.json")["generated"] == 0
    with np.load(output / "ElSilencio" / "mlp-42.npz") as saved:
        expected = read_json(v / "manifest.json")["windows"]
        assert list(saved["targets"][:, 0]) == [
            expected[k]["targets"]["DENEBR"] for k in saved["window_id"]
        ]


def test_cli_existing_run_and_development_only(fixture, monkeypatch):
    from osa_anurans_app.src import cli
    from osa_anurans_app.src.model import probe_evaluation

    config, workspace, version = fixture
    calls = []
    monkeypatch.setattr(experiments, "run_probe_experiments", lambda *a, **kw: calls.append("cv"))
    monkeypatch.setattr(probe_evaluation, "evaluate", lambda c, e, v: calls.append((e, v)))

    def run(*args):
        cli.execute(cli.parser().parse_args(["probe-experiments", *args]), config)

    run("--evaluate", str(workspace))
    run("--development-only")
    assert calls == [(workspace, version), "cv"]
    with pytest.raises(ValueError, match="conflicts"):
        run("--development-only", "--evaluate", str(workspace))
    other = version.parent / "other"
    other.mkdir()
    (other / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="--external"):
        run()
    run("--external", str(version), "--evaluate", str(workspace))
    assert calls == [(workspace, version), "cv", (workspace, version)]


def test_resume_and_standalone(fixture, monkeypatch):
    from osa_anurans_app.src import inference
    from osa_anurans_app.src.inference_inputs import InferenceOptions
    from osa_anurans_app.src.model.model import (
        MULTILABEL_TASK,
        MLPProbe,
        ProbeArtifact,
        save_artifact,
    )

    config, w, _ = fixture
    _, sources = inventory(config, w)
    cached_rows(w, sources[:1], "config", 2, generate=Backend)
    model = config.artifacts / "test-model"
    save_artifact(
        ProbeArtifact(MLPProbe(2, 1), ("DENEBR",), "config", "tiny", task=MULTILABEL_TASK), model
    )
    monkeypatch.setattr(inference, "BacpipePerch", lambda *a, **kw: pytest.fail())
    opts = InferenceOptions(dataset_dir=w, cache_only=True, model_run=model, selection="all")
    with pytest.raises(ValueError, match="1 incompatible"):
        inference.run_inference(config, opts)
    cached_rows(w, sources, "config", 2, generate=Backend)
    output = inference.run_inference(config, opts)
    report = read_json(output / "run_summary.json")
    assert report["cache_hits"] == 2 and report["scored_clips"] == 6
    assert not (config.artifacts / "catalog.sqlite").exists()


def test_invalid_frog_annotation_and_relocation(fixture):
    config, w, v = fixture
    root = config.artifacts.parent / "field"
    moved = root.rename(root.parent / "renamed")
    assert freeze(config, w, moved, check_release=False) == v
    with (moved / "strong_labels.csv").open("a") as f:
        f.write("unknown.WAV,H1,ANU,DENEBR,0,1\n")
    with pytest.raises(ValueError, match="missing audio"):
        freeze(config, w, moved, check_release=False)
