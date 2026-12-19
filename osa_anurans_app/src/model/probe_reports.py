"""Compare pooled, recording-disjoint predictions across matched training seeds."""

import csv

import numpy as np

from ..files import write_json
from .probe_plots import plot_comparison


def summarize(values, key):
    valid = len(values) == 3 and all(v is not None for v in values)
    return {
        key: float(np.mean(values)) if valid else None,
        key + "_std": float(np.std(values)) if valid else None,
        key + "_seeds": values,
    }


def _mean(metrics, key):
    values = [item[key] for item in metrics.values() if item[key] is not None]
    return float(np.mean(values)) if values else None


def _percent(n, total):
    return 100 * n / total if total else None


def _coverage(trial, runs):
    fits = [report for _, _, reports in runs for report in reports]
    trained = [r for r in fits if "training" in r]
    stats = [r["training"] for r in trained]
    missed = len(fits) - sum(t["updates"] > 0 for t in stats)
    mixers = [m for m in ("manifold", "multimix") if trained and trained[0]["settings"][m]]
    total_loss = sum(sum(t["weighted_loss_sum"].values()) for t in stats)
    batches = sum(sum(t["steps"].values()) for t in stats)
    diagnostics = []
    never = []
    intermittent = []
    for name in mixers:
        effective = [r for r in trained if name not in r["training"]["inactive"]]
        if not effective:
            never.append(name)
        elif len(effective) < len(fits):
            intermittent.append(name)
        retained = sum(sum(t["retained"][name].values()) for t in stats)
        slots = sum(t["target_slots"][name] for t in stats)
        active = sum(t["effective_batches"].get(name, 0) for t in stats)
        loss = sum(t["weighted_loss_sum"].get(name, 0) for t in stats)
        diagnostics.append(
            {
                "trial": trial,
                "mixer": name,
                "outer_fits": len(fits),
                "effective_fits": len(effective),
                "outer_folds": len({r["fold"] for r in fits}),
                "effective_folds": len({r["fold"] for r in effective}),
                "batches": batches,
                "effective_batches": active,
                "effective_batch_pct": _percent(active, batches),
                "effective_examples": sum(
                    t["mixed_rows_with_supervision"].get(name, 0) for t in stats
                ),
                "target_slots": slots,
                "retained_targets": retained,
                "retained_target_pct": _percent(retained, slots),
                "weighted_loss_sum": loss,
                "loss_share_pct": _percent(loss, total_loss),
            }
        )
    reasons = []
    if missed:
        reasons.append(f"{missed} outer fits without updates")
    if never:
        reasons.append("never effective: " + ", ".join(never))
    return {
        "eligible": bool(fits) and not reasons,
        "exclusion": "; ".join(reasons) if fits else "no outer fits",
        "intermittent_mixers": ",".join(intermittent),
    }, diagnostics


def _pu_differences(directory, per_class, coverage, seeds):
    rows = []
    for trial in ("mlp-vpu", "mlp-pu-mlc"):
        if not all(coverage.get(key, {}).get("eligible") for key in ("mlp", trial)):
            continue
        for code, values in per_class[trial].items():
            baseline = per_class["mlp"][code]
            for index, seed in enumerate(seeds):
                row = {"trial": trial, "species": code, "seed": seed}
                for metric in ("ap", "f1"):
                    a = values[metric + "_seeds"][index]
                    b = baseline[metric + "_seeds"][index]
                    row[metric + "_minus_mlp"] = None if a is None or b is None else a - b
                rows.append(row)
    if rows:
        with (directory / "pu_vs_mlp.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare(directory, development, species, results, seeds, metrics_fn):
    coverage = {}
    diagnostics = []
    for trial, runs in results.items():
        coverage[trial], details = _coverage(trial, runs)
        diagnostics.extend(details)
    if diagnostics:
        with (directory / "mixing.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    shared = np.logical_and.reduce(
        [
            np.isfinite(cv.probabilities[:, : len(species)])
            for trial, runs in results.items()
            if coverage[trial]["eligible"]
            for cv, _, _ in runs
        ]
    )
    rows = []
    per_class = {}
    for trial, runs in results.items():
        metrics = []
        # Excluded trials retain their available predictions for descriptive reporting.
        usable = (
            shared if coverage[trial]["eligible"] else np.ones_like(development.targets, dtype=bool)
        )
        fits = [report for _, _, reports in runs for report in reports if "training" in report]
        for seed, (cv, calls, reports) in zip(seeds, runs, strict=True):
            scores = np.where(usable, cv.probabilities[:, : len(species)], np.nan)
            items = metrics_fn(development.rows, species, development.targets, scores, calls)
            metrics.append(items)
            write_json(directory / trial / f"seed-{seed}" / "comparison_metrics.json", items)
        scored = [sum(m["scored"] for m in items.values()) for items in metrics]
        per_class[trial] = {
            code: {
                **summarize([m[code]["f1"] for m in metrics], "f1"),
                **summarize([m[code]["average_precision"] for m in metrics], "ap"),
            }
            for code in species
        }
        rows.append(
            {
                "trial": trial,
                **summarize(
                    [_mean(m, "average_precision") for m in metrics], "macro_average_precision"
                ),
                **summarize([_mean(m, "f1") for m in metrics], "macro_f1"),
                "species_with_ap": sum(
                    all(m[code]["average_precision"] is not None for m in metrics)
                    for code in species
                ),
                "assessed_pairs": int((development.targets >= 0).sum()),
                "scored_assessed_pairs": min(scored),
                **coverage[trial],
                "scored_pairs_by_seed": scored,
                "updates": sum(r["training"]["updates"] for r in fits),
                "max_parameters": max((r["parameters"] for r in fits), default=None),
                "outer_fit_seconds": sum(r["fit_seconds"] for r in fits),
                "branch_losses": [r["training"]["mean_losses"] for r in fits],
                "mixers": [
                    key for key in ("manifold", "multimix") if fits and fits[0]["settings"][key]
                ],
            }
        )
    _pu_differences(directory, per_class, coverage, seeds)
    rows.sort(
        key=lambda r: (
            not r["eligible"],
            r["macro_average_precision"] is None,
            -(r["macro_average_precision"] or 0),
        )
    )
    write_json(
        directory / "metrics.json",
        {
            "seeds": seeds,
            "species": species,
            "ranking": rows,
            "mixing": diagnostics,
            "per_class": per_class,
        },
    )
    with (directory / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selection = {"status": "insufficient_common_oof_coverage"}
    if rows[0]["eligible"] and rows[0]["macro_average_precision"] is not None:
        selection = {
            "status": "selected",
            "trial": rows[0]["trial"],
            "intermittent_mixers": rows[0]["intermittent_mixers"],
            "macro_average_precision": rows[0]["macro_average_precision"],
        }
    write_json(directory / "selection.json", selection)
    plot_comparison(directory)
