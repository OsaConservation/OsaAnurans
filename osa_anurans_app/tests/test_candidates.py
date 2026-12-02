"""Check mixed queue priorities and compatibility with the classifier's scores."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from osa_anurans_app.src.candidates import (
    _rank_composite,
    iter_uncertainty_scores,
    select_pools,
    write_candidates,
)
from osa_anurans_app.src.config import AppConfig, load_config, validate_config
from osa_anurans_app.src.model.model import LinearProbe, ProbeArtifact
from osa_anurans_app.src.records import EmbeddingRow, LabelCounts
from osa_anurans_app.src.scoring import score_candidate


@pytest.mark.parametrize(
    "probability, expected", [(0, 0), (0.2, 0.721928), (0.5, 1), (0.8, 0.721928), (1, 0)]
)
def test_uncertainty_is_bernoulli_entropy(probability, expected):
    assert score_candidate(probability) == pytest.approx(expected)


@pytest.mark.parametrize("limit", [2, 100])
def test_saved_candidates_have_unique_windows_and_ascending_queue_scores(tmp_path, limit, caplog):
    path = tmp_path / "embeddings.npy"
    np.save(path, np.array([[0, 0], [1, 0], [-1, 0], [0, 0]], dtype=np.float32))
    rows = [EmbeddingRow(f"w{i}", "recording", "config", path, i) for i in range(4)]
    model = LinearProbe(2, 2)
    with torch.no_grad():
        model.probe.weight[:] = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        model.probe.bias.zero_()
    artifact = ProbeArtifact(model, ("A", "B"), "config", "run")
    exhaustive = list(iter_uncertainty_scores(rows, artifact))
    output = tmp_path / "candidates.jsonl"
    # Reversing inputs must not change which tied windows are selected.
    count = write_candidates(
        output,
        list(reversed(rows)),
        artifact,
        3,
        limit,
        labels=[LabelCounts("w1", "A", 1), LabelCounts("w2", "B", 1)],
    )
    saved = [json.loads(line) for line in output.read_text().splitlines()]
    assert count == len(saved) == 2 * min(limit, 2)
    assert {row["window_id"] for row in saved} == {"w1", "w2"}
    assert "Skipping zero-norm embeddings" in caplog.text
    assert "w0" in caplog.text and "w3" in caplog.text
    for species in artifact.species_ids:
        actual = [row for row in saved if row["query_species_id"] == species]
        assert [row["score"] for row in actual] == [
            i / max(len(actual) - 1, 1) for i in range(len(actual))
        ]
        assert len({row["window_id"] for row in actual}) == len(actual)
        assert {(row["window_id"], row["query_species_id"]) for row in actual} <= {
            (window, species) for window, species, _ in exhaustive
        }


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_candidate_limit_is_rejected(tmp_path, limit):
    config = AppConfig((tmp_path,), tmp_path / "annotations.csv", tmp_path)
    assert config.candidates_per_species == 100
    with pytest.raises(ValueError, match="candidates_per_species"):
        validate_config(replace(config, candidates_per_species=limit))
    with pytest.raises(ValueError, match="candidates_per_species"):
        write_candidates(tmp_path / "candidates.jsonl", [], None, 4, limit, labels=[])


def test_candidate_limit_loads_from_toml(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "[paths]\naudio_roots = ['.']\nannotations_csv = 'annotations.csv'\n"
        "[candidates]\ncandidates_per_species = 3\n",
        encoding="utf-8",
    )
    assert load_config(config_path).candidates_per_species == 3


@pytest.mark.parametrize("batch_size", [1, 3])
def test_mixed_queue_prefers_high_composite_scores_and_breaks_ties(tmp_path, batch_size):
    path = tmp_path / "vectors.npy"
    # The classifier uses only x: x=0 gives probability 0.5 for both classes.
    # Four equally uncertain windows compete for three slots; IDs break the tie.
    windows = ["seed", "similar", "less-uncertain", "u-d", "u-c", "u-b", "u-a"]
    np.save(
        path, np.array([[4, 0], [3, 0], [1, 1], [0, 4], [0, 3], [0, 2], [0, 1]], dtype=np.float32)
    )
    rows = [EmbeddingRow(window, window, "config", path, i) for i, window in enumerate(windows)]
    model = LinearProbe(2, 2)
    with torch.no_grad():
        model.probe.weight[:] = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        model.probe.bias.zero_()
    artifact = ProbeArtifact(model, ("A", "B"), "config", "run")
    output = tmp_path / "candidates.jsonl"

    # One positive recording and balance=1/3 allocate one similarity slot out of four.
    count = write_candidates(
        output,
        list(reversed(rows)),
        artifact,
        batch_size,
        4,
        labels=[LabelCounts("seed", "A", 1)],
        similarity_balance=1 / 3,
    )
    saved = [json.loads(line) for line in output.read_text().splitlines()]
    assert count == 4
    assert [row["window_id"] for row in saved] == ["similar", "u-a", "u-b", "u-c"]
    assert [row["score"] for row in saved] == [0, 1 / 3, 2 / 3, 1]
    diagnostics = json.loads((tmp_path / "candidate-selection.json").read_text())["candidates"]
    assert [row["selection_method"] for row in diagnostics] == ["similarity"] + ["uncertainty"] * 3
    assert all(row["uncertainty"] == 1 for row in diagnostics[1:])
    for index, row in enumerate(diagnostics[1:]):
        assert row["presence_score"] == 0.5
        assert row["entropy"] == 1
        assert row["density"] == pytest.approx(0.7)
        assert row["neighbour_count"] == 5
        assert row["nearest_labelled_window_id"] == "seed"
        assert row["labelled_diversity"] == 0.5
        assert row["diversity"] == (0.5 if index == 0 else 0)
        assert row["composite_score"] == pytest.approx(0.81 if index == 0 else 0.71)


def test_density_and_diversity_can_outweigh_entropy():
    ranked, details = _rank_composite(
        [
            (
                "uncertain",
                {"density": 0.2, "diversity": 0.1, "nearest_labelled_window_id": "label"},
            ),
            (
                "representative",
                {"density": 0.9, "diversity": 0.5, "nearest_labelled_window_id": "label"},
            ),
        ],
        {"uncertain": 0.5, "representative": 0.8},
        np.eye(2),
        {"uncertain": 0, "representative": 1},
        [],
        2,
    )
    assert [window for window, _ in ranked] == ["representative", "uncertain"]
    assert details["representative"]["composite_score"] == pytest.approx(
        0.5 * score_candidate(0.8) + 0.3 * 0.9 + 0.2 * 0.5
    )
    assert select_pools([("representative", 0.8)], ranked, 2, 0.5) == [
        ("representative", "similarity", 0.8),
        ("uncertain", "uncertainty", pytest.approx(0.58)),
    ]


def test_diversity_uses_labels_similarity_picks_and_each_new_pick():
    windows = ["a", "b", "c", "d", "initial"]
    vectors = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=float)
    distances = {"a": 0.5, "b": 0.5, "c": 0.1, "d": 0.5, "initial": 0.5}
    scores = [
        (
            window,
            {"density": 0.5, "diversity": distances[window], "nearest_labelled_window_id": "label"},
        )
        for window in windows
    ]
    ranked, details = _rank_composite(
        scores,
        dict.fromkeys(windows, 0.5),
        vectors,
        {window: index for index, window in enumerate(windows)},
        ["initial"],
        4,
    )
    assert [window for window, _ in ranked] == ["a", "c", "b", "d"]
    assert [details[window]["diversity"] for window, _ in ranked] == [0.5, 0.1, 0, 0]
    assert all(item["density"] == 0.5 for item in details.values())
