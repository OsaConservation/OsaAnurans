from osa_anurans_app.src.annotations import load_snapshot, save_snapshot
from osa_anurans_app.src.model.multilabel import build_multilabel_dataset, recording_coverage
from osa_anurans_app.src.records import EmbeddingRow, LabelCounts


def test_multilabel_coverage_preserves_unknowns_and_counts_recordings(tmp_path):
    labels = [
        LabelCounts("one", "A", present=3, absent=1),
        LabelCounts("one", "B", present=1),
        LabelCounts("two", "A", present=1),
        LabelCounts("two", "B", present=1, absent=1),
        LabelCounts("three", "A", absent=2),
        LabelCounts("three", "C"),
        LabelCounts("missing", "D", present=1),
    ]
    snapshot = save_snapshot(
        tmp_path / "snapshot",
        labels,
        "bigquery",
        raw_answers=[
            {"window_id": "one", "query_species_id": "B", "annotator_id": "new-species"},
        ],
    )
    rows = [
        EmbeddingRow(window, recording, "cfg", tmp_path / "vectors.npy", index)
        for index, (window, recording) in enumerate(
            [("one", "first"), ("two", "first"), ("three", "second"), ("unused", "third")]
        )
    ]
    dataset = build_multilabel_dataset(
        rows, load_snapshot(snapshot), config_id="cfg", snapshot=snapshot
    )

    assert dataset.target("one", "A") == dataset.target("one", "B") == 1
    assert dataset.target("three", "A") == 0
    assert dataset.target("two", "B") is None  # tie
    assert dataset.target("three", "C") is None  # zero votes
    assert dataset.target("three", "B") is None  # unassessed
    assert dataset.labels["one", "A"] == labels[0]
    assert dataset.reference_seed_pairs == {("one", "B")}
    assert dataset.embedding_windows == 4
    assert dataset.unmatched_windows == dataset.unmatched_pairs == 1

    a, b, c, d = recording_coverage(dataset)
    assert (a.present_windows, a.present_recordings) == (2, 1)
    assert (a.absent_windows, a.absent_recordings) == (1, 1)
    assert (b.unknown_observed_windows, b.unassessed_windows) == (1, 1)
    assert (c.unknown_observed_windows, c.unassessed_windows) == (1, 2)
    assert d.species_id == "D"
    assert d.present_recordings == 0
