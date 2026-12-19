"""Command-line entry point for local workflows and explicit cloud actions.

Flow:
1. Parse arguments and load configuration.
2. Configure logs and show input/output paths.
3. Use the supplied command, or show the interactive menu.
4. Route the action to pipeline.py or publish.py.

Commands:
- import: Save window WAVs and embeddings; optional CSV for one-time seed labels.
- train: Train a classifier and save train/test results locally.
- multilabel-coverage: Report local multilabel recording coverage.
- probe-experiments: Compare BCE, Focal Tree-Min, vPU and PU-MLC probes.
- expert-suggestions: Rank expert annotation suggestions from saved CV results.
- merge-annotations: Export standard and expert answers with effective consensus.
- generate: Generate candidates using saved labels and an optional saved classifier.
- both: Import audio, train, and generate candidates locally.
- status: Show local catalog counts.
- cloud-usage: Show cloud resource usage and remaining configured budgets.
- publish: Upload WAVs to GCS, insert BigQuery metadata, then replace candidates.
- cleanup: Delete GCS window WAVs without current candidates or references.
- refresh: Read BigQuery answers into a local label snapshot.
- browse: Listen to saved annotation rows in a local browser.
- add-species: Import labeled audio, local vectors, and optional cloud references.
- inference: Score local recordings and report per-site calling activity.
"""

import argparse
import json
import logging
import os
import warnings
from dataclasses import replace
from pathlib import Path

from .catalog import Catalog
from .config import default_config, load_config
from .console_ui import (
    STEP_LABELS,
    Workflow,
    choose_probe_benchmark,
    choose_run,
    configure_workflow,
)
from .pipeline import generate_candidates_local, import_local, refresh_annotations, train_local

logger = logging.getLogger(__name__)


class _ConsoleFormatter(logging.Formatter):
    """Keep routine output plain; label warnings, errors, and debug messages."""

    def format(self, record):
        message = super().format(record)
        return message if record.levelno == logging.INFO else f"{record.levelname} {message}"


def configure_cloud_environment(config) -> None:
    """Use the configured project for SDK discovery and quota billing.

    Rules:
    - Preserve explicit environment overrides.
    - Hide only Google's Python 3.11 end-of-support notice; errors stay visible.
    """
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", config.project)
    os.environ.setdefault("GOOGLE_CLOUD_QUOTA_PROJECT", config.project)
    warnings.filterwarnings(
        "ignore",
        message=r"You are using a Python version .*google\.(api_core|cloud\.bigquery).*",
        category=FutureWarning,
        module=r"google\.api_core\._python_version_support",
    )


def parser() -> argparse.ArgumentParser:
    """Define global options and command-specific arguments.

    Rules:
    - Global options precede the command; command-specific options follow it.
    - No command selects interactive mode in main().
    - Defining/parsing commands does not run workflows or contact GCP.
    """
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config",
        type=Path,
        default=default_config(),
        help="Settings file (default: config.local.toml when present, otherwise config.example.toml)",
    )
    result.add_argument("--artifacts", type=Path, help="Override the local output directory")
    result.add_argument("--verbose", action="store_true")
    # Keep the command optional so launching without one opens the menu.
    commands = result.add_subparsers(dest="action")
    for name in ("import", "both"):
        command = commands.add_parser(
            name,
            help="Import local audio/labels"
            if name == "import"
            else "Import, train, and generate local candidates",
        )
        command.add_argument(
            "--limit-recordings",
            type=int,
            help="Small smoke run; samples annotated recordings across species first",
        )
        command.add_argument(
            "--skip-invalid",
            action="store_true",
            help="Skip unavailable/invalid audio and save an exclusion report",
        )
    for action, help_text in (
        ("train", "Train a classifier and save train/test results"),
        ("generate", "Generate candidates using a saved classifier or similarity only"),
        ("multilabel-coverage", "Report per-species coverage from saved labels and embeddings"),
    ):
        command = commands.add_parser(action, help=help_text)
        command.add_argument("--snapshot", type=Path)
        command.add_argument("--embedding-config")
        if action == "train":
            mode = command.add_mutually_exclusive_group()
            mode.add_argument(
                "--single-label", action="store_true", help="Use the legacy multiclass probe"
            )
            mode.add_argument(
                "--cv-folds", type=int, help="Override grouped CV fold count (0 disables CV)"
            )
        if action == "generate":
            command.add_argument(
                "--model-directory",
                type=Path,
                help="Saved classifier run; defaults to the latest compatible model",
            )
    commands.add_parser("status", help="Show local catalog counts")
    probe = commands.add_parser(
        "probe-experiments",
        help="Run development CV, then evaluate on Osa and registered El Silencio audio",
        description="Run development CV and evaluate both benchmarks when El Silencio is registered.",
    )
    probe.add_argument("--snapshot", type=Path)
    probe.add_argument("--embedding-config")
    probe.add_argument("--taxonomy", type=Path)
    probe.add_argument("--species-catalog", type=Path)
    probe.add_argument("--species", action="append", help="Include a catalog ID, repeatable")
    probe.add_argument("--pause-species", action="append", default=[], help="Pause an ID, repeatable")
    probe.add_argument("--benchmark", type=Path, help="Replay a saved experiment directory")
    probe.add_argument("--holdout-model", type=Path, help="Reuse a compatible model's holdout")
    probe.add_argument("--evaluate", type=Path, help="Refit a completed experiment for Osa and an external benchmark")
    probe.add_argument("--external", type=Path, help="Frozen external benchmark directory")
    probe.add_argument("--development-only", action="store_true", help="Stop after CV without scoring either benchmark")
    silencio = commands.add_parser("register-silencio", help="Freeze El Silencio labels and inventory")
    silencio.add_argument("--source", type=Path, default=Path(r"F:\Acoustics\Silencio"))
    silencio.add_argument("--dataset-dir", type=Path)
    register = commands.add_parser("register-dataset", help="Register isolated inference audio")
    register.add_argument("--dataset-dir", type=Path, required=True)
    roots = register.add_mutually_exclusive_group(required=True)
    roots.add_argument("--audio-dir", action="append", type=Path)
    roots.add_argument("--manifest", type=Path)
    register.add_argument("--timezone", default="America/Costa_Rica")
    cache = commands.add_parser("cache-dataset", help="Populate missing external Perch matrices")
    cache.add_argument("--dataset-dir", type=Path, required=True)
    cache.add_argument("--model-run", type=Path, required=True, help="Saved model or completed probe experiment")
    merge = commands.add_parser("merge-annotations", help="Export pooled standard and expert answers")
    merge.add_argument("--snapshot", type=Path)
    expert = commands.add_parser(
        "expert-suggestions", help="Rank possible label issues and unassessed species locally"
    )
    expert.add_argument(
        "--model-directory", type=Path, help="Saved CV run; defaults to the latest classifier"
    )
    expert.add_argument("--min-presence", type=float, default=0.5)
    expert.add_argument("--limit-per-species", type=int, default=20)
    commands.add_parser("cloud-usage", help="Show Google Cloud usage and remaining budgets")
    commands.add_parser("refresh", help="Fetch BigQuery answers and save a consensus snapshot")
    browse = commands.add_parser("browse", help="Browse saved annotations and local audio")
    browse.add_argument("--snapshot", type=Path, help="Saved snapshot; defaults to latest.json")
    browse.add_argument("--port", type=int, default=8765, help="Loopback port (default: 8765)")
    publish = commands.add_parser("publish", help="Replace cloud candidates with a saved local run")
    publish.add_argument("run_directory", type=Path)
    publish.add_argument(
        "--cleanup", action="store_true", help="Remove unused cloud window clips after publication"
    )
    commands.add_parser(
        "cleanup", help="Remove cloud audio without current candidates or references"
    )
    inference = commands.add_parser("inference", help="Score recordings and graph calling activity")
    source = inference.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog", action="store_true", help="Use already embedded corpus audio")
    source.add_argument("--dataset-dir", type=Path)
    inference.add_argument("--cache-only", action="store_true")
    source.add_argument("--audio-dir", action="append", type=Path, help="Scan a folder recursively")
    source.add_argument("--manifest", type=Path, help="CSV with source paths and optional metadata")
    inference.add_argument("--model-run", type=Path)
    inference.add_argument("--selection", choices=("unseen", "unlabeled", "all"), default="unseen")
    inference.add_argument("--snapshot", type=Path)
    inference.add_argument("--output-dir", type=Path)
    inference.add_argument("--timezone", default="America/Costa_Rica")
    inference.add_argument("--site-from-parent", action="store_true", help="Use parent folder names")
    inference.add_argument("--dry-run", action="store_true")
    inference.add_argument("--skip-invalid", action="store_true")
    add = commands.add_parser(
        "add-species", help="Import labeled audio and optional references to Google Cloud"
    )
    add.add_argument("--manifest", type=Path, required=True, help="JSON labeled audio manifest")
    return result


def display_paths(config) -> None:
    """Print input paths, local output directories, and GCS/BigQuery destinations.

    Notes:
    - Makes the configured read/write locations visible before execution.
    - Displaying a cloud destination does not connect to it.
    """
    print("Recordings READ:", *(str(path) for path in config.audio_roots), sep="\n  ")
    if config.annotations_csv is not None:
        print(f"Initial annotations READ: {config.annotations_csv}")
    else:
        print("Labels: saved snapshot; refresh from BigQuery for new answers")
    print(f"Embeddings/audio/annotation snapshots READ/WRITE: {config.artifacts}")
    print(f"Classifier, metrics, and candidates WRITE: {config.artifacts / 'runs'}")
    print(
        f"Optional cloud destination: {config.project}.{config.dataset}, gs://{config.bucket}/{config.prefix}/"
    )


def _annotation_store(config):
    """Create a BigQuery client and check read access before fetching annotations.

    Steps:
    1. Read Application Default Credentials.
    2. Check access to the configured BigQuery dataset/tables.

    Returns:
    - BigQueryStore; annotation reads do not require GCS access.

    Unhappy paths:
    - Preserve credential/IAM errors and explain how to check local credentials.
    """
    from .cloud.bigquery import BigQueryStore

    try:
        logger.info("Connecting to BigQuery and checking annotation access...")
        bq = BigQueryStore(config)
        bq.check_access()
        logger.info("BigQuery access confirmed")
    except Exception as exc:
        raise RuntimeError(
            "BigQuery access check failed. Run 'gcloud auth application-default login' "
            "if credentials are missing/expired, and check BigQuery IAM permissions."
        ) from exc
    return bq


def _execute_cloud(args, config) -> None:
    """Execute one explicit cloud command.

    Actions:
    - refresh:
        1. Fetch annotator answers from BigQuery.
        2. Count present/absent votes and save a local label snapshot.
    - publish:
        1. Upload only the saved candidates' window WAVs to GCS.
        2. Populate their window metadata in BigQuery.
        3. Replace candidates from a saved run.

    Reuse rules:
    - Check GCS in bulk; restore missing clips even if registered locally.
    - Check existing BigQuery window IDs in batches; insert only missing rows.
    - Reject conflicting window metadata or GCS file contents.
    """
    from .publish import check_cloud_access, cleanup_cloud_audio, publish_candidates

    if args.action == "refresh":
        print("Annotation snapshot:", refresh_annotations(config, _annotation_store(config)))
        return
    bq, storage = check_cloud_access(config)
    with Catalog(config.artifacts / "catalog.sqlite") as catalog:
        if args.action == "cleanup":
            directory = getattr(args, "run_directory", None)
            cleanup_cloud_audio(
                config,
                catalog,
                bq,
                storage,
                publication_manifest=directory / "publish.json" if directory else None,
            )
            return
        directory = args.run_directory.resolve()
        manifest = json.loads((directory / "candidates.json").read_text(encoding="utf-8"))
        # Read the saved run's candidate count and JSONL path for BigQuery replacement.
        published = publish_candidates(
            config,
            catalog,
            directory / "candidates.jsonl",
            manifest["count"],
            directory.name,
            bq,
            storage,
            cleanup=getattr(args, "cleanup", False),
        )
        if published:
            print("Published candidates:", manifest["count"])
        else:
            print("Run was already published; current cloud candidate queue preserved.")


def _probe_external(config, external, evaluation, development_only):
    if development_only:
        if evaluation or external:
            raise ValueError("--development-only conflicts with --evaluate and --external")
        return None
    if external:
        if not (external / "manifest.json").is_file():
            raise ValueError(f"Missing frozen benchmark manifest in {external}")
        return external
    workspace = config.artifacts / "inference-datasets" / "ElSilencio"
    if not workspace.exists() and not evaluation:
        print("El Silencio is not registered. Running development CV only.")
        return None
    versions = list((workspace / "benchmarks").glob("*/manifest.json"))
    if len(versions) != 1:
        raise ValueError(
            f"Found {len(versions)} El Silencio benchmarks. Specify --external PATH "
            "or use --development-only for CV alone."
        )
    return versions[0].parent


def execute(args, config, interactive: bool = False) -> None:
    """Call the function for the selected command.

    Order:
    1. Handle standalone, cloud, and status commands with early returns.
    2. For import/both, save window WAVs, embeddings, and CSV-derived labels.
    3. Train and/or generate candidates as explicitly selected.

    Interactive mode:
    - Collect all workflow choices before processing starts.
    - No prompts during imports, annotation fetching, training, or uploads.

    Notes:
    - train saves results only; generate reuses a model without retraining.
    - both retains the combined import/train/generate local workflow.
    """
    if args.action == "exit":
        return
    if args.action == "cloud-usage":
        from .cloud.usage import display_cloud_usage

        display_cloud_usage(config)
        return
    if args.action == "merge-annotations":
        from .pipeline import merge_annotations_local

        output = merge_annotations_local(config, snapshot=args.snapshot)
        print("Merged annotation snapshot:", output)
        print("Expert ties:", output / "expert_ties.csv")
        return
    if args.action == "register-silencio":
        from .silencio import freeze

        workspace = args.dataset_dir or config.artifacts / "inference-datasets" / "ElSilencio"
        print("Frozen benchmark:", freeze(config, workspace, args.source))
        return
    if args.action == "register-dataset":
        from .external_dataset import register
        from .inference_inputs import InferenceOptions

        options = InferenceOptions(audio_dir=args.audio_dir, manifest=args.manifest, timezone=args.timezone)
        print("Dataset:", register(config, args.dataset_dir, options))
        return
    if args.action == "cache-dataset":
        from .external_dataset import populate

        print("Verified recordings:", populate(config, args.dataset_dir, args.model_run))
        return
    if args.action == "probe-experiments":
        from .model.probe_experiments import run_probe_experiments

        benchmark = getattr(args, "benchmark", None)
        evaluation = getattr(args, "evaluate", None)
        external = getattr(args, "external", None)
        if interactive:
            selection = choose_probe_benchmark(config)
            if selection is None:
                return
            benchmark = selection if isinstance(selection, Path) else None
            if isinstance(selection, tuple):
                evaluation, external = selection
        external = _probe_external(
            config, external, evaluation, getattr(args, "development_only", False)
        )
        if external:
            print(f"Benchmark evaluation enabled for the Osa holdout and {external}", flush=True)
        if evaluation:
            if any(getattr(args, key, None) for key in (
                "snapshot", "embedding_config", "taxonomy", "species_catalog", "species",
                "pause_species", "benchmark", "holdout_model",
            )):
                raise ValueError("Use --evaluate without development options")
        else:
            evaluation = run_probe_experiments(
                config, snapshot=getattr(args, "snapshot", None),
                embedding_config=getattr(args, "embedding_config", None),
                taxonomy=getattr(args, "taxonomy", None),
                species_catalog=getattr(args, "species_catalog", None),
                include=getattr(args, "species", None), pause=getattr(args, "pause_species", ()),
                benchmark=benchmark,
                holdout_model=getattr(args, "holdout_model", None),
            )
            print("Development results:", evaluation, flush=True)
        if external:
            from .model.probe_evaluation import evaluate

            print("Benchmark reports:", evaluate(config, evaluation, external))
        return
    if args.action == "expert-suggestions":
        from .expert_suggestions import generate_expert_suggestions

        output = generate_expert_suggestions(
            config,
            model_directory=args.model_directory,
            min_presence=args.min_presence,
            limit_per_species=args.limit_per_species,
        )
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        print(f"Cleanlab label issues: {summary['label_issues']}")
        print(f"Unassessed species suggestions: {summary['unassessed_suggestions']}")
        print("Expert suggestions saved:", output)
        return
    if args.action == "browse":
        from .annotation_browser_server import run_browser

        run_browser(
            config,
            snapshot=getattr(args, "snapshot", None),
            port=getattr(args, "port", 8765),
        )
        return
    if args.action == "workflow":
        workflow = configure_workflow(config)
        if isinstance(workflow, str):
            execute(argparse.Namespace(action=workflow), config, interactive=True)
        elif workflow is not None:
            execute_workflow(workflow, config)
        return
    if args.action == "add-species":
        from .species import add_species, load_manifest

        print("Annotation snapshot:", add_species(config, load_manifest(args.manifest)))
        return
    if args.action == "inference":
        from .inference import InferenceOptions, run_inference

        if interactive:
            options = InferenceOptions(catalog=True)
        else:
            options = InferenceOptions(
                catalog=args.catalog, audio_dir=args.audio_dir, manifest=args.manifest,
                model_run=args.model_run, selection=args.selection, snapshot=args.snapshot,
                output_dir=args.output_dir, timezone=args.timezone,
                site_from_parent=args.site_from_parent, dry_run=args.dry_run,
                skip_invalid=args.skip_invalid,
                dataset_dir=args.dataset_dir, cache_only=args.cache_only,
            )
        run_inference(config, options)
        return
    if args.action in {"refresh", "publish", "cleanup"}:
        if args.action == "publish" and interactive:
            directory = choose_run(config)
            if directory is not None:
                _execute_cloud(
                    argparse.Namespace(action="publish", run_directory=directory), config
                )
            return
        _execute_cloud(args, config)
        return
    if args.action == "status":
        with Catalog(config.artifacts / "catalog.sqlite") as catalog:
            print(f"Recordings: {len(catalog.recordings())}; windows: {len(catalog.windows())}")
            print("Embedding configurations:", ", ".join(catalog.config_ids()) or "none")
            print("Pending cloud windows:", len(catalog.pending_windows()))
        return
    if args.action == "multilabel-coverage":
        from .model.multilabel import recording_coverage
        from .pipeline import load_multilabel_local

        dataset = load_multilabel_local(
            config, snapshot=args.snapshot, config_id=args.embedding_config
        )
        print(f"Snapshot: {dataset.snapshot}")
        print(f"Embedding configuration: {dataset.config_id}")
        print(f"Annotated windows with embeddings: {len(dataset.rows)}/{dataset.embedding_windows}")
        print(
            f"Annotations without embeddings: {dataset.unmatched_windows} windows, "
            f"{dataset.unmatched_pairs} window/species pairs"
        )
        print("Window counts below use only annotated windows with embeddings.")
        heading = "{:<12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}"
        print(
            heading.format(
                "Species",
                "Present win",
                "Absent win",
                "Unresolved",
                "Unassessed",
                "Present rec",
                "Absent rec",
            )
        )
        for item in recording_coverage(dataset):
            print(
                heading.format(
                    item.species_id,
                    item.present_windows,
                    item.absent_windows,
                    item.unknown_observed_windows,
                    item.unassessed_windows,
                    item.present_recordings,
                    item.absent_recordings,
                )
            )
        return
    # For both, import updates latest.json before training selects its inputs.
    if args.action in {"import", "both"}:
        import_local(
            config,
            limit_recordings=getattr(args, "limit_recordings", None),
            skip_invalid=getattr(args, "skip_invalid", False),
        )
    if args.action == "generate":
        directory = generate_candidates_local(
            config,
            model_directory=args.model_directory,
            snapshot=args.snapshot,
            config_id=args.embedding_config,
        )
        print("Candidates saved:", directory)
        return
    if args.action not in {"train", "both"}:
        return
    if getattr(args, "cv_folds", None) is not None:
        config = replace(config, cv_folds=args.cv_folds)
    directory = train_local(
        config,
        snapshot=getattr(args, "snapshot", None),
        config_id=getattr(args, "embedding_config", None),
        single_label=getattr(args, "single_label", False),
    )
    print("Training results saved:", directory)
    if args.action == "both":
        directory = generate_candidates_local(config, model_directory=directory)
        print("Candidates saved:", directory)


def execute_workflow(workflow: Workflow, config) -> None:
    """Run the confirmed plan in order; any failure stops subsequent steps.

    Rules:
    - Publish only the selection returned by this workflow's generation step.
    - Completed local artifacts are retained if a later step fails.
    - Never request more input after processing starts.
    """
    workflow = Workflow.from_selection(list(workflow.steps), workflow.species_manifest)
    refreshed = False
    directory = None
    model_directory = None
    for index, step in enumerate(workflow.steps, start=1):
        print(flush=True)
        logger.info("Step %s/%s: %s", index, len(workflow.steps), STEP_LABELS[step])
        if step == "import":
            import_local(config)
        elif step == "add-species":
            from .species import add_species

            if workflow.species_manifest is None:
                raise ValueError("Select and review a species manifest before starting")
            add_species(config, workflow.species_manifest)
            refreshed = True
        elif step == "refresh":
            if refreshed:
                logger.info(
                    "Using the complete annotation snapshot fetched by labeled audio import"
                )
            else:
                refresh_annotations(config, _annotation_store(config))
        elif step == "train":
            model_directory = train_local(config)
            print("Training results saved:", model_directory)
        elif step == "generate":
            directory = generate_candidates_local(config, model_directory=model_directory)
            print("Candidates saved:", directory)
        elif step == "publish":
            _execute_cloud(argparse.Namespace(action="publish", run_directory=directory), config)
        elif step == "cleanup":
            _execute_cloud(
                argparse.Namespace(
                    action="cleanup",
                    run_directory=directory if "publish" in workflow.steps else None,
                ),
                config,
            )
    print("Workflow completed.")


def main(argv=None) -> int:
    """Set up the CLI, execute one action, and return a process exit code.

    Steps:
    1. Parse arguments and configure console logging.
    2. Load configuration, apply the artifact override, and attach a file log.
    3. Display paths and select/execute an action.
    4. Close the file log even if execution fails.

    Exit codes:
    - 0: Action completed.
    - 1: A handled workflow error occurred.
    - 130: Interrupted by the user; completed artifacts are retained.

    Notes:
    - argparse handles --help and invalid arguments before workflow execution.
    - argv=None reads process arguments; tests can pass an explicit list.
    """
    args = parser().parse_args(argv)
    console = logging.StreamHandler()
    console.setFormatter(_ConsoleFormatter("%(message)s"))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=[console])
    handler = None
    try:
        config = load_config(args.config)
        configure_cloud_environment(config)
        if args.artifacts:
            config = replace(config, artifacts=args.artifacts.resolve())
        config.artifacts.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(config.artifacts / "pipeline.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logging.getLogger().addHandler(handler)
        # Gather the complete plan before starting any workflow steps.
        interactive = args.action is None
        if not interactive:
            print("Config:", args.config.resolve())
            if args.action != "inference":
                display_paths(config)
        if interactive:
            args.action = "workflow"
        execute(args, config, interactive)
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, ImportError, TypeError) as error:
        logger.error("%s", error, exc_info=args.verbose)
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted. Completed artifacts and pending cloud uploads are retained.")
        return 130
    finally:
        # Avoid leaving an open file/duplicate handler when main() is called again.
        if handler is not None:
            logging.getLogger().removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
