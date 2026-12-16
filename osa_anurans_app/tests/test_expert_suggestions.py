import csv
import json

import numpy as np
import pytest
from osa_anurans_app.src.annotations import save_snapshot
from osa_anurans_app.src.config import AppConfig
from osa_anurans_app.src.expert_queue import ExpertQueue
from osa_anurans_app.src.expert_suggestions import generate_expert_suggestions
from osa_anurans_app.src.files import write_json
from osa_anurans_app.src.records import LabelCounts


@pytest.fixture
def cv_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    data = [
        *((f"present-{index}", 1, 0.95) for index in range(12)),
        *((f"absent-{index}", 0, 0.05) for index in range(12)),
        ("questionable-absence", 0, 0.99),
        ("questionable-presence", 1, 0.01),
        ("seed", 0, 1.0),
        ("unassessed-high", -1, 0.92),
        ("unassessed-lower", -1, 0.8),
        ("unassessed-weak", -1, 0.49),
        ("unscored", -1, np.nan),
        ("tied", -1, 0.99),
        ("only-unresolved", -1, 0.99),
    ]
    labels = [
        LabelCounts(window, "A", present=target, absent=1 - target)
        for window, target, _ in data
        if target >= 0
    ]
    labels.extend(
        LabelCounts(window, "B", present=1)
        for window, target, _ in data
        if target < 0 and window != "only-unresolved"
    )
    labels.extend([LabelCounts("tied", "A", 1, 1), LabelCounts("only-unresolved", "B")])
    snapshot = save_snapshot(
        tmp_path / "snapshot",
        labels,
        "test",
        raw_answers=[{"window_id": "seed", "query_species_id": "A", "annotator_id": "new-species"}],
    )
    write_json(run / "annotations.json", {"snapshot": str(snapshot)})
    write_json(run / "cv_summary.json", {"version": 1, "species_ids": ["A"], "actual_folds": 2})
    with (run / "cv_examples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window_id", "recording_id", "validation_fold"])
        for index, (window, _, _) in enumerate(data):
            writer.writerow([window, f"recording-{index}", 1 + index % 2])
    (run / "split.csv").write_text("recording_id,partition\nouter,test\n", encoding="utf-8")
    np.save(run / "cv_targets.npy", np.array([[target] for _, target, _ in data], dtype=np.int8))
    np.save(run / "cv_pred_probs.npy", np.array([[score] for _, _, score in data]))
    return AppConfig((tmp_path,), None, tmp_path), run


def test_expert_suggestions_use_cleanlab_and_rank_unassessed_pairs(cv_run):
    config, run = cv_run
    output = generate_expert_suggestions(config, model_directory=run, limit_per_species=1)
    with (output / "suggestions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["window_id"], row["saved_label"], row["kind"]) for row in rows] == [
        ("questionable-absence", "absent", "check_label"),
        ("questionable-presence", "present", "check_label"),
        ("unassessed-high", "unknown", "check_unassessed"),
    ]
    assert [row["priority"] for row in rows] == ["1", "2", "3"]
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["label_issues"] == 2
    assert summary["species"]["A"]["unassessed_above_minimum"] == 2
    assert summary["species"]["A"]["unassessed_suggestions"] == 1


def test_expert_suggestions_reject_outer_test_recordings(cv_run):
    config, run = cv_run
    (run / "split.csv").write_text("recording_id,partition\nrecording-0,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid recording membership"):
        generate_expert_suggestions(config, model_directory=run)


def test_expert_suggestions_skip_reviewed_windows_and_fill_limit(cv_run):
    config, run = cv_run
    first_report = generate_expert_suggestions(config, model_directory=run)
    ExpertQueue(config.artifacts).save(
        {
            "report_id": first_report.name,
            "window_id": "unassessed-high",
            "expert_name": "Expert",
            "submission_id": "a" * 32,
            "answers": {"A": "unsure"},
        }
    )
    snapshot = config.artifacts / "snapshot"
    with (snapshot / "answers.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "window_id": "questionable-absence",
            "query_species_id": "B",
            "provenance_title": "expert_review",
            "response": "present",
        }) + "\n")

    output = generate_expert_suggestions(config, model_directory=run, limit_per_species=1)
    with (output / "suggestions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["window_id"], row["kind"]) for row in rows] == [
        ("questionable-presence", "check_label"),
        ("unassessed-lower", "check_unassessed"),
    ]
