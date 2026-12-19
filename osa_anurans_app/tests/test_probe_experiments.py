import csv
import json

import numpy as np
import pytest
import torch
from osa_anurans_app.src.config import AppConfig
from osa_anurans_app.src.model import probe_experiments as experiments
from osa_anurans_app.src.model.multilabel import build_multilabel_dataset
from osa_anurans_app.src.model.taxonomy import FocalTreeMin, Taxonomy
from osa_anurans_app.src.records import EmbeddingRow, LabelCounts


def test_targets_and_focal_tree_min():
    tree = Taxonomy.project(
        {"A": ("Family", "Genus", "one"), "B": ("Family", "Genus", "two")},
        ("A", "B"),
    )
    targets = tree.targets(np.array([[1, -1], [0, -1], [0, 0], [1, 1]]))
    np.testing.assert_array_equal(targets[:, 2:], [[1, 1], [-1, -1], [0, 0], [1, 1]])
    scores = torch.tensor([[0.8, 0.7, 0.2, 0.5], [0.8, 0.2, 0.3, 0.4]])
    logits = scores.logit().requires_grad_()
    actual = FocalTreeMin(tree, 2)(logits, torch.tensor([[1, -1, 1, 1], [0, 0, 0, 0]]))
    p = -(0.8**2) * np.log(0.2)
    assert actual.item() == pytest.approx((6 * p - 0.2**2 * np.log(0.8)) / 7)
    actual.backward()
    assert logits.grad[0, 2] < 0
    assert logits.grad[1, 0] > 0
    extreme = torch.tensor([[1000.0, -1000.0, -1000.0, 0.0]])
    assert FocalTreeMin(tree, 0)(extreme, torch.tensor([[1, -1, 1, 1]])).item() == 1000
    assert FocalTreeMin(tree, 2)(extreme, torch.full_like(extreme, -1)).item() == 0


def test_probe_benchmark_replay_and_production_isolation(tmp_path, monkeypatch):
    vectors = np.array([[1, 0], [-1, 0]] * 10, dtype=np.float32)
    path = tmp_path / "vectors.npy"
    np.save(path, vectors)
    rows = [EmbeddingRow(str(i), f"recording-{i}", "config", path, i) for i in range(len(vectors))]
    labels = [
        LabelCounts(row.window_id, species, present=int(i % 2 == 0), absent=i % 2)
        for i, row in enumerate(rows)
        for species in ("SCIELA", "SCIBOU")
    ]
    dataset = build_multilabel_dataset(rows, labels, config_id="config", snapshot=tmp_path)
    monkeypatch.setattr(experiments, "load_multilabel_local", lambda *args, **kwargs: dataset)
    pointer = tmp_path / "latest.json"
    pointer.write_text("original", encoding="utf-8")
    config = AppConfig((), None, tmp_path, epochs=1, cv_folds=2, device="cpu")

    monkeypatch.setitem(experiments.SCHEDULE, "epochs", 2)
    run = experiments.run_probe_experiments(config, pause=("SCIBOU",))
    replay = experiments.run_probe_experiments(config, benchmark=run)
    assert pointer.read_text(encoding="utf-8") == "original"
    assert not (tmp_path / "runs").exists()

    def ranking(directory):
        with (directory / "comparison.csv").open(newline="") as handle:
            return [
                {k: v for k, v in row.items() if k != "outer_fit_seconds"}
                for row in csv.DictReader(handle)
            ]

    assert ranking(run) == ranking(replay)
    assert json.loads((replay / "coverage_change.json").read_text())["change"] == 0
    benchmark = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    assert benchmark["modeled_species"] == ["SCIELA"]
    with (run / "split.csv").open(encoding="utf-8", newline="") as handle:
        split = list(csv.DictReader(handle))
    development = {row["recording_id"] for row in split if row["partition"] == "development"}
    assert development.isdisjoint(benchmark["held_out_recordings"])
    assert not (run / "final").exists()
    assert not list(run.rglob("holdout.npz"))
    metrics = json.loads((run / "metrics.json").read_text())
    assert {row["trial"] for row in metrics["ranking"]} == {
        "species-bce",
        "mlp",
        "mlp-both",
        "mlp-hierarchy",
        "mlp-both-hierarchy",
        "mlp-vpu",
        "mlp-pu-mlc",
    }
    with (run / "pu_vs_mlp.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 6
    assert len(metrics["seeds"]) == 3
    assert (
        metrics["ranking"][0]["trial"] == json.loads((run / "selection.json").read_text())["trial"]
    )
    for name in ("overall-metrics", "per-class-f1"):
        assert (run / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    validation = [int(row["window_id"]) for row in split if row["fold"] == "1"]
    for name in experiments.TRIALS:
        fold = run / name / f"seed-{config.seed}" / "fold-1"
        with (fold / "threshold-cv" / "cv_examples.csv").open() as handle:
            inner_ids = {int(row["window_id"]) for row in csv.DictReader(handle)}
        assert inner_ids.isdisjoint(validation)
        assert {f"recording-{i}" for i in inner_ids} <= development
        if experiments.TRIALS[name].pu:
            assert set(map(int, json.loads((fold / "pu_pool.json").read_text()))) == inner_ids
        raw, scores, calls = experiments.score_experimental_probe(fold, vectors[validation])
        with np.load(fold / "validation.npz") as stored:
            np.testing.assert_allclose(raw, stored["raw"])
            np.testing.assert_allclose(scores, stored["scores"])
            np.testing.assert_array_equal(calls, stored["calls"])


@pytest.mark.parametrize("name", ["mlp-vpu", "mlp-pu-mlc"])
def test_pu_masks_and_gradients(name):
    from osa_anurans_app.src.model.probe_mixing import TrainingStep

    def evaluate(other):
        step = TrainingStep(experiments.TRIALS[name], ("A", "B"), 12, None)
        inputs = torch.tensor([[0.8, 0.2], [0.2, 0.9]]).logit().requires_grad_()
        model = torch.nn.Identity()
        assert step(model, inputs, torch.zeros_like(inputs)) is None
        loss = step(model, inputs, torch.tensor([[1, 0], [other, -1]]))
        loss.backward()
        assert inputs.grad[:, 1].eq(0).all()
        assert inputs.grad[:, 0].isfinite().all()
        report = step.report()
        assert report["updates"] == 1
        assert report["pu_counts"]["unlabeled"] == {"A": 2, "B": 0}
        assert report["pu_counts"]["missing_positive_batches"] == {"A": 1, "B": 2}
        return loss.item(), inputs.grad

    value, gradient = evaluate(0)
    unknown, other_gradient = evaluate(-1)
    assert value == unknown
    torch.testing.assert_close(gradient, other_gradient)
    if name == "mlp-vpu":
        assert value == pytest.approx(np.log(0.5) - np.log(0.8))


def test_full_pu_matches_probability_space_formula_and_gradients():
    from unittest.mock import Mock

    from osa_anurans_app.src.model.probe_pu import pu_loss

    x = torch.tensor([[0.2, 2.0], [-0.4, -1.0]], dtype=torch.float64, requires_grad=True)
    positive = torch.eye(2, dtype=torch.bool)
    pairs, beta = Mock(), Mock()
    pairs.permutation.return_value = [0]
    beta.beta.return_value = 0.25
    actual = pu_loss(torch.nn.Identity(), x, positive, "pu-mlc", pairs, beta)
    beta.beta.assert_called_once_with(0.3, 0.3)
    probabilities = (x / x.new_tensor([0.3, 1.0])).sigmoid()
    mean = probabilities.mean(0)
    variational = mean.detach() ** 0.55 * mean.log() - probabilities.diag().log()
    pseudo = x.sigmoid().masked_fill(positive, 1)
    target = 0.25 * pseudo[0] + 0.75 * pseudo[1]
    predicted = (0.25 * x[0] + 0.75 * x[1]).sigmoid()
    expected = (variational + (target.log() - predicted.log()).square()).sum()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x), torch.autograd.grad(expected, x))


@pytest.mark.parametrize("size", [1, 3])
def test_full_pu_constant_and_extreme_logits(size):
    from osa_anurans_app.src.model.probe_mixing import TrainingStep

    step = TrainingStep(experiments.TRIALS["mlp-pu-mlc"], ("A", "B"), 12, None)
    x = torch.tensor([[1000.0, -1000.0]] * size, requires_grad=True)
    loss = step(torch.nn.Identity(), x, torch.ones_like(x))
    loss.backward()
    assert loss.isfinite() and x.grad.isfinite().all()


def test_fractional_extrema_exclude_unknown_logits():
    tree = Taxonomy.project({"A": ("F", "G", "a"), "B": ("F", "H", "b")}, ("A", "B"))
    logits = torch.tensor([[0.0, 8.0, 0.0, 0.0, -8.0]], requires_grad=True)
    labels = torch.tensor([[0.4, -1.0, 0.4, 0.4, -1.0]])
    loss = FocalTreeMin(tree, 2)(logits, labels)
    assert loss.item() == pytest.approx(-0.25 * np.log(0.5))
    loss.backward()
    assert logits.grad.isfinite().all()
    assert logits.grad[0, [1, 4]].eq(0).all()


def test_strict_mixed_targets_and_parallel_weights():
    from osa_anurans_app.src.model.probe_mixing import combine, mixed_targets

    labels = torch.tensor([[1.0, -1.0], [0.0, 1.0]])
    weights = torch.tensor([[0.7, 0.3], [0.0, 1.0], [1e-20, 1.0]])
    actual = mixed_targets(weights, labels, weights > 0)
    torch.testing.assert_close(actual, torch.tensor([[0.7, -1.0], [0.0, 1.0], [1e-20, -1.0]]))
    assert combine({"manifold": 0, "multimix": 3}) == 1
    assert combine({"manifold": 2}) == 2
    assert combine({"multimix": 3}) == 3
    assert combine({}) is None


def test_cli_and_menu_dispatch_same_experiment(tmp_path, monkeypatch):
    from osa_anurans_app.src import cli

    calls = []
    monkeypatch.setattr(
        experiments, "run_probe_experiments", lambda config, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(cli, "choose_probe_benchmark", lambda config: tmp_path)
    config = AppConfig((), None, tmp_path)
    cli.execute(cli.parser().parse_args(["probe-experiments", "--benchmark", str(tmp_path)]), config)
    cli.execute(cli.parser().parse_args(["probe-experiments"]), config, interactive=True)
    assert calls[0] == calls[1]
    assert calls[0]["benchmark"] == tmp_path


def test_empty_intersection_skips_multimix():
    from osa_anurans_app.src.model.model import MLPProbe
    from osa_anurans_app.src.model.probe_mixing import TrainingStep, Trial

    model = MLPProbe(2, 2)
    assert model.hidden(torch.eye(2)).shape == (2, 1024)
    step = TrainingStep(Trial(multimix=True), ("a", "b"), 12, None)
    assert step(model, torch.eye(2), torch.tensor([[1.0, -1.0], [-1.0, 0.0]])) is None
    assert step.report()["inactive"] == ["multimix"]
    assert step.report()["updates"] == 0


def test_inactive_trial_does_not_erase_other_scores(tmp_path):
    from types import SimpleNamespace

    from osa_anurans_app.src.model.probe_reports import compare

    data = SimpleNamespace(
        rows=[SimpleNamespace(recording_id=i) for i in range(2)],
        targets=np.array([[0], [1]]),
    )
    runs = {}
    for name in [*experiments.TRIALS, "additional"]:
        runs[name] = []
        for seed in range(3):
            inactive = name == "mlp-both"
            unranked = name == "additional"
            values = [1.0, 0.0] if seed == 2 else [0.0, 1.0]
            if unranked:
                values = [0.0, 1.0]
            scores = np.full((2, 1), np.nan) if inactive else np.array(values)[:, None]
            report = {
                "fold": 1,
                "training": {
                    "weighted_loss_sum": {},
                    "steps": {"skipped": 1},
                    "target_slots": {"multimix": 128},
                    "retained": {"multimix": {"A": 0}},
                    "effective_batches": {},
                    "mixed_rows_with_supervision": {},
                    "inactive": ["multimix"] if inactive or unranked else [],
                    "updates": 0 if inactive else 1,
                    "mean_losses": {},
                },
                "parameters": 1,
                "fit_seconds": 0,
                "settings": {"manifold": False, "multimix": inactive or unranked},
            }
            runs[name].append(
                (SimpleNamespace(probabilities=scores), np.zeros((2, 1), dtype=bool), [report])
            )
    compare(tmp_path, data, ("A",), runs, [0, 1, 2], experiments._metrics)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(metrics["ranking"]) == 8
    assert metrics["ranking"][0]["macro_average_precision"] == pytest.approx(2.5 / 3)
    descriptive = metrics["ranking"][-2]
    assert descriptive["trial"] == "additional"
    assert descriptive["macro_average_precision"] == 1
    assert not descriptive["eligible"]
    assert json.loads((tmp_path / "selection.json").read_text())["trial"] != "additional"
    assert metrics["ranking"][-1]["macro_average_precision"] is None
    assert metrics["per_class"]["mlp-both"]["A"]["f1"] is None
    assert metrics["per_class"]["mlp"]["A"]["f1"] == 0


def test_intermittent_mixing_and_loss_contributions():
    from osa_anurans_app.src.model.model import MLPProbe
    from osa_anurans_app.src.model.probe_mixing import TrainingStep
    from osa_anurans_app.src.model.probe_reports import _coverage

    model = MLPProbe(2, 2)
    step = TrainingStep(experiments.TRIALS["mlp-both"], ("a", "b"), 42, None)
    x = torch.eye(2).repeat(4, 1)
    full = step(model, x, x)
    partial = step(model, x, torch.where(x == 1, x, -1.0))
    assert partial is not None
    stats = step.report()
    assert stats["steps"] == {"manifold+multimix": 1, "manifold": 1}
    assert sum(stats["weighted_loss_sum"].values()) == pytest.approx((full + partial).item())
    assert stats["weighted_loss_sum"]["multimix"] == pytest.approx(
        stats["mean_losses"]["multimix"] / 3
    )

    first = {"fold": 1, "settings": {"manifold": True, "multimix": True}, "training": stats}
    second = {**first, "fold": 2, "training": {**stats, "inactive": ["multimix"]}}

    def assess(*reports):
        return _coverage("mlp-both", [(None, None, reports)])

    status, details = assess(first)
    assert status["eligible"]
    assert details[1]["effective_batch_pct"] == 50
    assert details[1]["retained_target_pct"] == 50
    assert details[1]["effective_examples"] == 128
    assert sum(item["loss_share_pct"] for item in details) == pytest.approx(100)
    status, details = assess(first, second)
    assert status["eligible"] and status["intermittent_mixers"] == "multimix"
    assert details[1]["effective_folds"] == 1
    assert not assess(second)[0]["eligible"]
    assert not assess(first, {**first, "training": {**stats, "updates": 0}})[0]["eligible"]
