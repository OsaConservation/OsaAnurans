"""Refit frozen development experiments and report two independent benchmark panels."""

import csv
import logging
from dataclasses import asdict, replace

import numpy as np

from ..audio import file_hash, recording_windows
from ..catalog import Catalog
from ..external_dataset import cached_rows, digest, inside, inventory
from ..files import write_json
from ..inference_inputs import read_json
from ..pipeline import new_run_id
from ..silencio import table
from .dataloader import ProbeDataset
from .model import choose_device, load_artifact, save_artifact
from .multilabel_cv import CrossValidation
from .probe_experiments import TRIALS, _fit_trial, _metrics, _predict
from .probe_mixing import BETA, CONCENTRATION, SYNTHETIC
from .probe_plots import plot_comparison
from .probe_pu import PU_SETTINGS
from .probe_reports import _mean, _pu_differences, summarize
from .taxonomy import Taxonomy

logger = logging.getLogger(__name__)


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _array(path):
    return np.load(path, allow_pickle=False)


def _osa(config, experiment, manifest):
    split = list(table(experiment / "split.csv"))
    with Catalog(config.artifacts / "catalog.sqlite", read_only=True) as catalog:
        indexed = {r.window_id: r for r in catalog.embedding_rows(manifest["embedding_config"])}
    held = set(manifest["held_out_recordings"])
    seen = set()
    folds = {}
    groups = {"development": [], "holdout": []}
    for item in split:
        wid, rid = item["window_id"], item["recording_id"]
        row = indexed.get(wid)
        if not row or row.recording_id != rid or wid in seen:
            raise ValueError(f"Invalid experiment window {wid}")
        seen.add(wid)
        part = "holdout" if rid in held else "development"
        if item["partition"] != part or item["fold"] != folds.setdefault(rid, item["fold"]):
            raise ValueError(f"Recording crosses partitions: {rid}")
        if part == "development" and int(item["fold"]) < 1:
            raise ValueError("Invalid development fold")
        groups[part].append(row)
    datasets = []
    for part, rows in groups.items():
        targets = _array(experiment / f"{part}_targets.npy")
        if (
            not rows
            or targets.shape != (len(rows), len(manifest["modeled_species"]))
            or not np.isin(targets, [-1, 0, 1]).all()
        ):
            raise ValueError(f"Missing or inconsistent {part} examples")
        datasets.append(ProbeDataset(rows, targets))
    return *datasets, [int(folds[r.recording_id]) for r in datasets[0].rows]


def _thresholds(folder, train, folds, tree, hierarchy, seed):
    keys = tree.keys if hierarchy else tree.species
    targets = tree.targets(train.targets) if hierarchy else train.targets
    summary = read_json(folder / "cv_summary.json")
    if tuple(summary["species_ids"]) != keys or summary["seed"] != seed:
        raise ValueError(f"CV output order or seed mismatch: {folder}")
    expected = [(r.window_id, r.recording_id, f) for r, f in zip(train.rows, folds, strict=True)]
    observed = [
        (r["window_id"], r["recording_id"], int(r["validation_fold"]))
        for r in table(folder / "cv_examples.csv")
    ]
    scores = _array(folder / "cv_pred_probs.npy")
    if (
        observed != expected
        or scores.shape != targets.shape
        or not np.array_equal(targets, _array(folder / "cv_targets.npy"))
    ):
        raise ValueError(f"CV alignment mismatch: {folder}")
    return CrossValidation(
        train.rows, targets, scores, np.array(folds), len(set(folds)), seed
    ).threshold_report(keys)


def _experiment(experiment):
    manifest = read_json(experiment / "benchmark.json")
    metrics = read_json(experiment / "metrics.json")
    trials = {k: {**asdict(t), "hierarchy": t.hierarchy} for k, t in TRIALS.items()}
    if (
        manifest["trials"] != trials
        or manifest["pu"] != PU_SETTINGS
        or manifest["mixing"]
        != dict(
            beta=BETA,
            concentration=CONCENTRATION,
            synthetic=SYNTHETIC,
            manifold_weight=2 / 3,
            multimix_weight=1 / 3,
        )
        or manifest["optimizer"] != "AdamW"
        or manifest["weight_decay"] != 1e-6
        or manifest["schedule"] != "cosine"
        or metrics["species"] != manifest["modeled_species"]
        or metrics["seeds"] != manifest["seeds"]
        or len(set(manifest["seeds"])) != 3
        or len(manifest["seeds"]) != 3
        or sorted(r["trial"] for r in metrics["ranking"]) != sorted(TRIALS)
        or file_hash(experiment / "taxonomy.json") != manifest["taxonomy_sha256"]
    ):
        raise ValueError("A completed compatible seven-trial experiment is required")
    tree = Taxonomy.project(
        {k: tuple(v) for k, v in manifest["species_paths"].items()},
        tuple(manifest["modeled_species"]),
    )
    if list(map(list, tree.paths)) != manifest["node_paths"]:
        raise ValueError("Invalid saved taxonomy layout")
    return manifest, metrics["ranking"], tree


def _refit(config, experiment, tree, train, folds, seeds, output):
    device = choose_device(config.device)
    hashes = {}
    for trial, spec in TRIALS.items():
        for seed in seeds:
            name = f"{trial}/seed-{seed}"
            src = experiment / name
            thresholds = _thresholds(src, train, folds, tree, spec.hierarchy, seed)
            folder = output / name
            logger.info("Fitting on Osa development recordings: %s", name)
            artifact, report = _fit_trial(
                trial, tree, train, None, replace(config, seed=seed), device, folder
            )
            if not report["training"]["updates"]:
                raise ValueError(f"No development updates for {name}")
            artifact.thresholds = {key: v["threshold"] for key, v in thresholds.items()}
            save_artifact(artifact, folder)
            report.update(
                trial=trial,
                thresholds=thresholds,
                cv_hashes={p.name: file_hash(p) for p in src.glob("cv_*") if p.is_file()},
            )
            write_json(folder / "evaluation.json", report)
            hashes[name] = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}
    write_json(output / "hashes.json", hashes)
    return hashes


def _external(data, sources, cache, tree):
    codes = tuple(k for k in tree.species if k in data["taxonomy"])
    rows = []
    targets = []
    sites = []
    windows = data["windows"]
    for source in sources:
        r = source.recording
        for w, row in zip(recording_windows(r), cache[r.recording_id], strict=True):
            item = windows.get(w.window_id)
            if (
                not item
                or item["recording_id"] != r.recording_id
                or row.window_id != w.window_id
                or (item["start"], item["end"], item["rate"])
                != (w.start_sample, w.end_sample, w.sample_rate)
            ):
                raise ValueError(f"Unmatched external target {w.window_id}")
            rows.append(row)
            targets.append([item["targets"][k] for k in codes])
            sites.append(item["site"])
    allowed = [0, 1] if data["dataset"] == "ElSilencio" else [-1, 0, 1]
    if len(rows) != len(windows) or not np.isin(targets, allowed).all():
        raise ValueError("External window inventory mismatch")
    return ProbeDataset(rows, np.array(targets)), codes, np.array(sites)


def _measures(dataset, codes, scores, calls, thresholds, indices=None):
    idx = np.arange(len(dataset)) if indices is None else indices
    items = _metrics(
        [dataset.rows[i] for i in idx], codes, dataset.targets[idx], scores[idx], calls[idx]
    )
    for key, m in items.items():
        m["precision_at_20_n"] = min(20, m["scored"])
        m["threshold_method"] = thresholds[key]["method"]
        if m["average_precision"] is None or m["threshold_method"] != "oof_max_f1":
            for metric in ("precision", "recall", "f1"):
                m[metric] = None
    return items


def _panel(directory, title, models, ranking, seeds, tree, dataset, codes, sites, batch_size):
    directory.mkdir(parents=True)
    idx = [tree.species.index(k) for k in codes]
    coverage = []
    for i, code in enumerate(codes):
        labels = dataset.targets[:, i]
        coverage.append(
            dict(
                species=code,
                positive=int((labels == 1).sum()),
                negative=int((labels == 0).sum()),
                unknown=int((labels < 0).sum()),
                recordings=len(
                    {r.recording_id for r, y in zip(dataset.rows, labels, strict=True) if y >= 0}
                ),
                sites=len(set(sites[labels >= 0])) if sites is not None else None,
                positive_sites=len(set(sites[labels == 1])) if sites is not None else None,
                scorable=bool((labels == 1).any() and (labels == 0).any()),
            )
        )
    _csv(directory / "coverage.csv", coverage)
    if not any(row["scorable"] for row in coverage):
        write_json(
            directory / "status.json",
            dict(reason="No species with both positive and negative support", species=codes),
        )
        return
    summary = []
    per_class = {}
    details = []
    by_site = []
    all_results = {}
    for entry in ranking:
        name = entry["trial"]
        results = []
        for seed in seeds:
            folder = models / name / f"seed-{seed}"
            model = load_artifact(folder, "cpu")
            thresholds = read_json(folder / "evaluation.json")["thresholds"]
            raw = _predict(model, dataset, batch_size)
            hierarchy = TRIALS[name].hierarchy
            if model.config_id != dataset.rows[0].config_id or model.species_ids != (
                tree.keys if hierarchy else tree.species
            ):
                raise ValueError("Model output order changed")
            scores = tree.project_scores(raw) if hierarchy else raw
            calls = scores >= model.presence_cutoffs()
            if hierarchy:
                calls = tree.close_calls(calls)
            raw, scores, calls = raw[:, idx], scores[:, idx], calls[:, idx]
            binary = np.array([thresholds[k]["method"] == "oof_max_f1" for k in codes])
            np.savez_compressed(
                directory / f"{name}-{seed}.npz",
                window_id=[r.window_id for r in dataset.rows],
                recording_id=[r.recording_id for r in dataset.rows],
                species=codes,
                targets=dataset.targets,
                raw=raw,
                scores=scores,
                calls=np.where(binary, calls, -1),
            )
            metrics = _measures(dataset, codes, scores, calls, thresholds)
            results.append(metrics)
            details.extend(dict(trial=name, seed=seed, species=k, **m) for k, m in metrics.items())
            if sites is not None:
                for site in sorted(set(sites)):
                    sub = _measures(
                        dataset, codes, scores, calls, thresholds, np.flatnonzero(sites == site)
                    )
                    by_site.extend(
                        dict(trial=name, seed=seed, site=site, species=k, **m)
                        for k, m in sub.items()
                    )
        all_results[name] = results
        per_class[name] = {
            k: {
                **summarize([m[k]["average_precision"] for m in results], "ap"),
                **summarize([m[k]["f1"] for m in results], "f1"),
            }
            for k in codes
        }
    common = [
        k
        for k in codes
        if all(per_class[r["trial"]][k]["f1"] is not None for r in ranking if r["eligible"])
    ]
    for entry in ranking:
        name = entry["trial"]
        results = all_results[name]
        summary.append(
            dict(
                trial=name,
                eligible=entry["eligible"],
                exclusion=entry["exclusion"],
                assessed_pairs=int((dataset.targets >= 0).sum()),
                f1_species=common,
                **summarize(
                    [_mean(m, "average_precision") for m in results], "macro_average_precision"
                ),
                **summarize(
                    [
                        _mean({k: m[k] for k in common}, "f1")
                        if all(m[k]["f1"] is not None for k in common)
                        else None
                        for m in results
                    ],
                    "macro_f1",
                ),
            )
        )
    _csv(directory / "comparison.csv", summary)
    _csv(directory / "per_species.csv", details)
    _csv(directory / "sites.csv", by_site)
    _pu_differences(directory, per_class, {r["trial"]: r for r in ranking}, seeds)
    write_json(
        directory / "metrics.json",
        dict(title=title, seeds=seeds, species=codes, ranking=summary, per_class=per_class),
    )
    plot_comparison(directory)


def evaluate(config, experiment, benchmark):
    workspace = benchmark.parent.parent
    uid, sources = inventory(config, workspace)
    manifest, ranking, tree = _experiment(experiment)
    train, test, folds = _osa(config, experiment, manifest)
    if {s.recording.recording_id for s in sources} & {
        r.recording_id for r in train.rows + test.rows
    }:
        raise ValueError("External recording overlaps Osa split")
    config = replace(config, **manifest["settings"])
    cache = cached_rows(workspace, sources, manifest["embedding_config"], train[0][0].size)
    data = read_json(benchmark / "manifest.json")
    if (
        benchmark.resolve() != inside(workspace, "benchmarks", digest(data))
        or data["uuid"] != uid
        or not data["dataset"].isalnum()
        or data["dataset"].casefold() in {"osa", "models"}
    ):
        raise ValueError("Wrong dataset or modified label snapshot")
    external, codes, sites = _external(data, sources, cache, tree)
    run = inside(workspace, "runs", new_run_id())
    output = run / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    crosswalk = []
    for code in sorted(set(data["taxonomy"]) | set(tree.species)):
        osa = " ".join(manifest["species_paths"][code][-2:]) if code in tree.species else None
        crosswalk.append(
            dict(code=code, source=data["taxonomy"].get(code), osa=osa, mapped=code in codes)
        )
    _csv(output / "crosswalk.csv", crosswalk)
    seeds = manifest["seeds"]
    prior = []
    for path in (workspace / "runs").glob("*/run_summary.json"):
        previous = read_json(path)
        if previous.get("benchmark") == benchmark.name:
            prior.append(path.parent.name)
    provenance = dict(
        previous_evaluations=sorted(prior),
        experiment=str(experiment.resolve()),
        benchmark=benchmark.name,
        dataset_uuid=uid,
        dataset=data["dataset"],
        config=manifest["embedding_config"],
        cache_hits=len(cache),
        cache_misses=0,
        generated=0,
        seeds=seeds,
        experiment_hashes={p.name: file_hash(p) for p in experiment.iterdir() if p.is_file()},
    )
    write_json(run / "run_summary.json", dict(provenance, status="preflight"))
    if not codes:
        raise ValueError(f"No shared species. See {output}")
    models = output / "models"
    hashes = _refit(config, experiment, tree, train, folds, seeds, models)
    for label, dataset, keys, site in [
        ("Osa", test, tree.species, None),
        (data["dataset"], external, codes, sites),
    ]:
        for name, files in hashes.items():
            if any(file_hash(models / name / f) != sha for f, sha in files.items()):
                raise ValueError(f"Frozen model changed: {name}")
        logger.info("Scoring %s with frozen models", label)
        title = f"{label} · {experiment.name} · {benchmark.name[:10]}"
        _panel(
            inside(output, label),
            title,
            models,
            ranking,
            seeds,
            tree,
            dataset,
            keys,
            site,
            config.batch_size,
        )
    write_json(
        run / "run_summary.json", dict(provenance, status="completed", models=digest(hashes))
    )
    return output
