# Console app guide

Import audio, fetch labels, train a classifier, and publish candidates for annotation.
For the website and its local server, start with the [main README](../README.md).

## Start the app

Run from `C:\OsaAnurans` on Windows. Install Python 3.11, uv, and the Google Cloud
CLI first.

```powershell
# Install the locked dependencies.
uv sync --project osa_anurans_app --locked

# Sign in for cloud access. You do not need to repeat this for every run.
gcloud auth application-default login

# Open the menu.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli
```

- You need access to the project's BigQuery dataset and GCS bucket for cloud steps.
- The first embedding run downloads about 414 MB of Perch model weights.
- The default installation supports CPU. CUDA needs a compatible GPU setup.
- Settings come from `config.local.toml` when present, otherwise `config.example.toml`.

## Choose a workflow

- **Import new audio:** read recordings from `inputs/audio-inbox/`; save five-second clips and embeddings locally.
- **Import labeled audio:** read `inputs/species.json`; add labels and optional references to Google Cloud.
- **Fetch latest annotations:** save BigQuery votes as a local label snapshot.
- **Train classifier:** save the model and train/test results locally. Do not generate candidates.
- **Generate candidates:** use current labels and the new or latest compatible saved classifier; save a separate selection locally. Without a classifier, use similarity only.
- **Upload candidates:** upload selected clips and replace the website's candidate queue. Existing annotations stay.
- **Remove unused cloud audio clips:** delete window clips without current candidates or references. Keep local files and BigQuery metadata/annotations.

Use **Up/Down** to move, **Space** to toggle, and **Continue** to review your choices.
Choose **Start workflow** to run everything without more prompts. **Esc** cancels.

- Fetch + train + generate are selected by default.
- Uploading automatically includes generation, but does not force training.
- For evaluation only, select **Train classifier** and uncheck generation/upload.
- To reuse a saved model, select **Generate candidates** without training.
- To train from saved labels, uncheck fetching.
- A failed step stops the workflow; completed work is kept for retry.

### Example: import recordings and update the website

1. Copy recordings into `osa_anurans_app/inputs/audio-inbox/`. Subfolders work too.
2. Open the app.
3. Select **Import new audio**, **Fetch latest annotations**, **Train**, **Generate candidates**, and **Upload**.
4. Review the plan and start.
5. Open the website to label the new candidates.

New recordings start with unknown labels. Importing audio does not assume a species
is absent. Completed imports are reused on later runs.

## Browse saved annotations

Choose **Browse annotations** in the opening menu, or run:

```powershell
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli browse
```

- Open the printed local URL. Stop the server with **Ctrl+C**.
- Each row is one saved answer, including repeated annotations of the same clip.
- Filter by species, answer, or annotator name; search recording filenames/window IDs.
- Select a row to listen and generate its spectrogram. Changing pages clears playback.
- Source offsets describe the original recording; each saved clip plays from zero.
- Missing local audio stays visible as an unavailable clip.
- Browsing uses local files and needs no cloud credentials or model. It does not edit answers.
- Run `refresh` to fetch newer answers, then restart `browse`. Reloading the page alone
  does not fetch annotations. Snapshots containing only aggregate CSV labels need a refresh
  before individual answers can be shown.
- Use `browse --snapshot <directory>` for an older snapshot, or `browse --port 8123`
  if the default port 8765 is occupied. Selecting an older snapshot leaves training defaults unchanged.

### Expert annotation queue

1. Run `expert-suggestions` to generate a local report.
2. Open the URL printed by `browse` and select **Expert annotation queue**. From another
   machine on the LAN, replace `127.0.0.1` with the host's private IP address.
3. Enter **Expert Name** and select **Start review**. Listen and draft **Present**,
   **Absent**, or **Unsure**, then select **Save review** to submit the clip's answers.
4. Open **Add another species** to cycle a species through green (present), red (absent),
   and grey (unsure). Previously present species start green. Confirm those prefilled
   answers explicitly to save them as part of your review.

New reports skip clips with any saved expert answer, including **Unsure**. The
generator checks the local expert database and the selected run's snapshot.
The queue uses the newest completed suggestion report. Use **Suggestion type** to
work through possible label issues or possible additional species. Use **Progress**
to revisit saved suggestions. Enter the same expert name to resume the current
report with your most recent saved answer per species. Named answers append to
the `expert_annotations` table in `outputs/expert-decisions.sqlite`. Starting the
new browser removes the old replace-in-place decisions. Expert answers remain local.

### Merge standard and expert annotations

`train`, `multilabel-coverage`, and `generate` automatically use a frozen merged
snapshot when expert answers exist. For each window and species, expert answers
take precedence. Every expert present or absent vote counts, and unsure votes
contribute neither. Tied or unsure-only expert results stay unknown in training,
even if standard votes resolve the pair. Other species on the clip retain their
standard consensus.

Run `merge-annotations` to export a snapshot without training, and open it with
`browse --snapshot <merged-directory>` to filter by provenance. The export keeps
original rows and expert rows in `answers.jsonl`, tagged `standard_annotation` or
`expert_review` in `provenance_title`. If a source contains only consensus counts,
those counts remain available in the original snapshot identified in `merge.json`.
`expert_ties.csv` lists tied and unsure-only window–species pairs. A merged snapshot
can be supplied explicitly to `train --snapshot` to reproduce its label inputs.
Anyone who can reach the browser port can save expert decisions.

## Import labeled clips or add a species

Edit `osa_anurans_app/inputs/species.json`, then choose **Import labeled audio**.

- Use WAV or MP3 clips that are **exactly five seconds** long.
- Audio paths are relative to the JSON file; absolute paths also work.
- Use a species ID for an existing species, or scientific/common names to declare one.
- Use `present` or `absent`. Labels for other species remain unknown.
- Set `add_as_reference` to `true` to show a present clip in the website's reference carousel.
- A new species needs at least one present reference in the batch.

### Example: label clips for an existing species

```json
{
  "species": [
    {
      "species_id": "SCIBOU",
      "audio": "labeled-audio/scibou-present.wav",
      "response": "present"
    },
    {
      "species_id": "SCIBOU",
      "audio": "labeled-audio/scibou-absent.wav",
      "response": "absent"
    }
  ]
}
```

### Example: add a species with a reference clip

```json
{
  "species": [
    {
      "scientific_name": "Smilisca phaeota",
      "common_name": "New Granada cross-banded treefrog",
      "audio": "references/smilisca-phaeota.mp3",
      "response": "present",
      "add_as_reference": true
    }
  ]
}
```

- IDs use the first three letters of each scientific-name word: `Smilisca phaeota` becomes `SMIPHA`.
- Matching species are reused; conflicting names/IDs are rejected.
- Embeddings and window clips are saved locally. Only reference clips are uploaded during this step.
- Labels are written to BigQuery, then all annotations are fetched. A separate fetch step reuses that result.
- This step writes to the cloud **even when candidate upload is unchecked**; it keeps the current queue.
- References use annotator ID `new-species`; label-only clips use `labeled-audio-import`.
- Reimporting identical files adds no votes. Moving a file is fine; re-encoding changes its identity.
- Editing an imported answer or changing its reference status is not supported yet.

## Settings and files

### Check Google Cloud usage

Choose **Check Google Cloud usage** in the opening menu, or run:

```powershell
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli cloud-usage
```

- Shows used, budget, and remaining **GiB** for each category.
- BigQuery queries: completed jobs created this UTC month across the configured project.
- BigQuery storage: current logical bytes in the configured dataset.
- GCS storage: current bucket bytes, including retained versions and soft-deleted objects.
- GCS downloads: monthly network bytes sent from the bucket; a delayed Monitoring estimate, not billable egress.
- Missing permissions or measurements appear as **unavailable**, not zero. Other categories still load.
- Read-only: no BigQuery SQL, service shutdown, or changes to Google Cloud limits.

Optional settings in your active config:

```toml
[usage]
bq_query_budget_gib = 1024
bq_storage_budget_gib = 10
gcs_storage_budget_gib = 10
# Set your own monthly traffic budget to display remaining download usage.
# gcs_download_budget_gib = 100
```

- These are personal reporting budgets, not guaranteed free allowances.
- Download budget is unset by default. Usage still appears when Monitoring is available.
- Warns at 90%; negative remaining values show how much a budget is exceeded.
- Storage is a current snapshot, not the monthly average used for billing.
- Other projects, datasets, and buckets may also consume your billing account's allowances.
- Query reporting needs project-wide job visibility (`bigquery.jobs.listAll`);
  download reporting needs the Monitoring API and `monitoring.timeSeries.list`.

### Configure paths and training

To customize settings, copy `config.example.toml` to `config.local.toml` if you do
not already have one. Paths in that file are relative to its directory.

```toml
[paths]
audio_roots = ['inputs/audio-inbox']
species_manifest = 'inputs/species.json'
artifacts = 'outputs'

[training]
epochs = 50
device = 'auto'

[candidates]
candidates_per_species = 100
similarity_balance = 25
```

- Edit the existing sections in your config; keep its cloud settings.
- Epochs and candidate limits are config settings, not menu options.
- Change the output directory only when you intend to use a different local dataset.

```text
osa_anurans_app/
  inputs/
    audio-inbox/          New recordings
    species.json          Labeled-audio manifest
    references/           Reference clips you supply
    labeled-audio/        Other labeled clips you supply
  outputs/
    catalog.sqlite        Recording/window IDs and embedding locations
    checkpoints/          Cached Perch model
    embeddings/           Local vectors
    windows/v1/           Five-second audio clips
    annotations/          Saved BigQuery votes and consensus
    runs/                 Separate runs for models/results and candidate selections
    imports/              Audio import reports
    species-imports/      Labeled-audio import receipts
    pipeline.log          Progress and errors
```

- Keep `outputs/`: training depends on its local embeddings.
- Embeddings are never uploaded to Google Cloud.
- Identical recording bytes share an ID. Windows use that ID and their source bounds.
- Short final windows repeat audio to reach five seconds; standalone playback starts at zero.
- Run one import at a time per output directory.

## How labels and candidates work

- **Consensus:** count present vs. absent votes; ignore unsure. A strict majority wins; ties stay unknown. Repeated submissions count as additional votes.
- **Training:** the default multilabel probe learns an independent presence probability for each species. It uses resolved present and absent pairs, including windows with several present species. Unknown pairs are masked in the loss and metrics. A species needs examples of both responses to get a model output.
- **Test split:** keep whole recordings together, targeting roughly 80% training / 20% test per species and response. If a response occurs in just one recording, keep that recording in training. Shared recordings can limit test coverage.
- **Cross-validation:** by default, split the training recordings into up to five grouped folds. Each fold scores its held-out recordings, including unknown pairs on annotated windows. Species missing either response in a fold's training data receive no scores in that fold.
- **Thresholds:** maximize F1 per species using out-of-fold scores on known pairs, breaking ties in favor of the higher cutoff. Species with fewer than two recordings for either response or incomplete known-pair predictions use 0.5. Fit the final probe on the full training partition and apply the saved thresholds when evaluating the outer test set.
- **Similarity:** find clips close to positive examples in embedding space.
- **Species pools:** `candidate-selection.json` reports eligible, labelled, and
  unlabelled window counts per species. Labelled windows include effective present
  and absent consensus, including resolved reference seeds outside the holdout.
  Unlabelled windows include unassessed, tied, and unsure-only pairs. Reference
  seeds are excluded from both the eligible and unlabelled pools.
- **Uncertainty:** compute Bernoulli entropy in bits for each clip–species pair.
  A presence score of 0.5 gives maximum uncertainty (1). Scores of 0 or 1
  give zero uncertainty. The per-species decision thresholds are separate.
- **Composite selection:** fill the slots after similarity with 50% entropy,
  30% density, and 20% diversity. Density uses exact cosine searches against
  unlabelled windows, with up to 10 neighbours from distinct other recordings
  and midpoint percentiles. Diversity is distance to the nearest window in
  the union of resolved labels and the current species batch, including
  similarity picks. Each composite pick joins that batch before the next
  selection. Already labelled clips have zero diversity. Zero-norm windows
  are skipped with a warning. The local report records both labelled-only
  diversity and the diversity used when a clip was selected.
- **Mix:** fewer positive recordings means more similarity candidates. The default similarity fraction is `25 / (25 + positive_recordings)`.
- **Exclusions:** similarity skips clips already labeled present or absent for that species. Uncertainty may revisit ordinary labels. Both skip test recordings and supplied reference/template clips for that species.
- **Small datasets:** when no species has both responses, training saves a similarity-only run.
- **Serving:** saved scores represent queue rank. The API samples with a preference for lower scores; separate website sessions can receive different orders.

## Individual commands

Run **Probe experiments** from the menu or use the command below. The seven
configurations are linear species BCE and six 1024-unit ReLU MLPs. Species
BCE and Focal Tree-Min each run plain and with both supervised mixers.
The two remaining MLPs use basic vPU and full PU-MLC.

```powershell
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli probe-experiments
```

- Use `--pause-species SCIELA` to exclude a species from this experiment, or
  repeat `--species` to fit only specified catalog IDs.
- Use `--holdout-model path/to/model-run` to reuse a compatible classifier's
  holdout. With one registered El Silencio benchmark the command continues
  after development ranking to score both the Osa holdout and El Silencio.
  Use `--development-only` to stop after CV. With multiple versions select
  one using `--external PATH`. Without a registered workspace only CV runs.
- Each configuration uses three seeds and 100 epochs of AdamW per fit. Nested
  recording-grouped CV learns F1 thresholds inside each training fold. With K
  folds, budget up to 21 × K × (K + 1) fits.
- Both PU trials use the same training windows as plain MLP. Each window
  has at least one known label among the fitted species. Every batch member
  belongs to the unlabeled pool, including confirmed positives. Only
  positives supply explicit supervision. Species without positives in a
  batch contribute no loss. Entirely positive-free batches skip the update.
- PU-MLC follows the [authors' COCO example](https://github.com/TAKELAMAG/PU-MLC)
  with gamma 0.55 and alpha 1, a temperature floor of 1e-6 and consistency
  weight 1. Mixup pairs the two halves of a shuffled batch with one
  Beta(0.3, 0.3) draw on frozen input embeddings. An odd middle row
  participates only in the variational term. Scoring uses plain sigmoids.
- Check each PU fit's `pu_pool.json` for window IDs and `mask_audit.json`
  for cumulative positive and unlabeled counts in contributing batches.
  `pu_vs_mlp.csv` gives paired AP and F1 differences by species and seed
  for eligible comparisons.
- Supervised mixing uses the post-ReLU features. Both branches run in parallel with
  weights 2/3 for Manifold and 1/3 for MultiMix. Only labels known for all
  contributors count. The sole supervised branch takes full weight. Check
  fold reports for empty batches, inactive branches and skipped updates.
- Open `overall-metrics.png` and `per-class-f1.png` for development means
  and standard deviations. Ranking uses three-seed mean species macro AP
  on assessed pairs shared by eligible configurations.
- Intermittent mixing remains eligible if every outer fit made optimizer
  updates and each enabled mixer produced a supervised mixture of distinct
  clips at least once across the run. Otherwise the configuration is
  unranked. Its available scores are descriptive and may cover fewer pairs.
  See `comparison.csv` for reasons and per-seed counts.
- `mixing.csv` summarizes each mixer over outer fits. Effective batches have
  at least one supervised mixture of distinct clips. Retention counts all
  known targets divided by all generated output slots. Loss share uses the
  sum of actual weighted branch losses, including single-branch fallback.
  A fold counts as effective if any seed mixed successfully in that fold.
- See `comparison.csv` and `selection.json` inside the printed directory under
  `outputs/probe-experiments/`. Run again with `--benchmark path/to/experiment`
  to reuse the saved inputs and splits.

### Osa and El Silencio benchmarks

Run from the repository root. After registration and caching, plain
`probe-experiments` runs CV and both benchmarks. To finish a completed
development run without repeating CV, use `--evaluate` with its directory.

```powershell
$python = '.\osa_anurans_app\.venv\Scripts\python.exe'
$experiment = '.\osa_anurans_app\outputs\probe-experiments\20261217T194407Z-b26ecd87'
$dataset = '.\osa_anurans_app\outputs\inference-datasets\ElSilencio'
& $python -m osa_anurans_app.src.cli register-silencio --source 'F:\Acoustics\Silencio' --dataset-dir $dataset
& $python -m osa_anurans_app.src.cli cache-dataset --dataset-dir $dataset --model-run $experiment
& $python -m osa_anurans_app.src.cli probe-experiments --evaluate $experiment
```

- Registration reads the WAVs and the two source tables `strong_labels.csv`
  and `taxonomy_dict.csv`. Unmarked frog species are assumed absent. Calls
  label every overlapping window. Padding adds no events. Registration
  protects the source roots and content hashes from active imports using
  `outputs/external-registry`. Re-register the same recordings after moving
  audio. Keep the registry with the app's artifacts.
- Only `cache-dataset` generates Perch vectors in this workflow. Repeating it
  reuses validated recordings and repairs missing or corrupt matrices.
  It can also take a saved standalone model directory. Never place evaluation
  audio in the inbox. Re-encoding or cropping can evade exact hash checks.
- The final command is also available through **Probe experiments** for
  workspaces under `outputs/inference-datasets`. It requires a complete cache.
  It fits all seven configurations on development recordings for three seeds,
  using thresholds from each seed's saved out-of-fold scores. Both benchmarks
  use the same 21 models. This exposes the Osa holdout. Reserve fresh data for
  final validation if you use these reports to guide model development.
- Look in `runs/<run-id>/evaluation/` under the dataset for `models/`,
  `crosswalk.csv`, and the `Osa/` and `ElSilencio/` panels. Read
  `comparison.csv`, `coverage.csv`, `per_species.csv` and the plots in each.
  Scores remain in development order. Unranked trials are descriptive.
  AP requires both classes. Macro F1 uses species with learned CV thresholds
  across eligible trials and seeds. A saved call of -1 means unavailable.
  Benchmark scores never change the development selection.
- To reuse the cache for standalone inference, use `inference --dataset-dir
  PATH --cache-only --model-run MODEL --selection all --timezone America/Bogota`.
  Dataset mode always requires verified cached rows. Other audio collections
  can use `register-dataset --dataset-dir PATH --audio-dir ROOT` or a source
  CSV via `--manifest`. Each new label format needs its own reader to produce
  a frozen benchmark before evaluation.

### Other commands

Use these instead of the menu when you want one step. All examples run from the
repository root.

```powershell
# Import a small sample locally.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli import --limit-recordings 10

# Audit the saved labels before designing multilabel training.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli multilabel-coverage

# Fetch votes, then train locally.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli refresh
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli train

# Generate candidates separately, reusing the latest compatible classifier.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli generate

# Rank expert annotation suggestions from saved out-of-fold scores.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli expert-suggestions

# Import labeled audio and optional references.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli add-species --manifest osa_anurans_app/inputs/species.json

# Replace RUN_ID with a directory created by candidate generation.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli publish osa_anurans_app/outputs/runs/RUN_ID

# Remove unused cloud window clips.
.\osa_anurans_app\.venv\Scripts\python.exe -m osa_anurans_app.src.cli cleanup
```

- `train` saves a multilabel model locally. Use `train --single-label` to fit the previous multiclass probe when working with a presence-only dataset. Generation can load models from either workflow.
- Set `[training].cv_folds` in the config or use `train --cv-folds 3` to change the fold count. Use `0` to disable CV and use 0.5 thresholds. A five-fold run fits up to five fold probes plus the final probe.
- CV runs save `cv_examples.csv` in matrix row order, `cv_pred_probs.npy` and `cv_targets.npy` in species column order, and `cv_summary.json` with coverage and threshold decisions. Unknown targets are `-1`, unavailable scores are NaN, and the outer test recordings are excluded from these files.
- `cv_binary_predictions.csv` includes window and recording IDs, fold, start time in the source recording, source path, filename, and one column per species. Calls at or above the saved threshold are `1`, lower calls are `0`, and unavailable scores are blank. The export excludes windows identified as seeds in the annotation snapshot or as references in local import receipts.
- `expert-suggestions` uses the selected CV run's original annotation snapshot. It writes a ranked `suggestions.csv` and a coverage `summary.json` under `outputs/expert-suggestions/`. Cleanlab flags resolved pairs with enough recording coverage. Unassessed suggestions come from windows with at least one resolved annotation and no vote record for the suggested species. Tied and unsure-only pairs are omitted, as are reference seed pairs.
- Use `expert-suggestions --model-directory path/to/run` to select a saved CV run. `--min-presence` (default `0.5`) and `--limit-per-species` (default `20`) control unassessed suggestions. Cleanlab label issues are listed first. Scores are model evidence for an annotator to check.
- `multilabel-coverage` reads the saved annotation snapshot and local embedding index.
  It reports present and absent window counts and distinct recording counts per species.
  Unresolved pairs have tied votes or only unsure votes. Unassessed pairs have no saved
  entry for that species. Both are unknown targets. Use `--snapshot` and
  `--embedding-config` to override the defaults from `latest.json`.
- `generate` never trains. Use `generate --model-directory path/to/model-run` to choose a particular saved classifier.
- Generation reads the current labels and preserves the saved model's original test-recording exclusions. It creates a new selection without overwriting earlier runs.
- Add `--cleanup` to `publish` to clean up after uploading.
- Add `--skip-invalid` to `import` to skip bad audio and save an exclusion report.
- Global options go before the command: `...src.cli --config path/to/config.toml train`.

## Cloud behavior and recovery

- Publication uploads only selected candidate clips, verifies them, and inserts missing recording/window metadata before replacing the queue.
- Cleanup protects current candidates and references. Annotation-only cloud clips can be deleted because training uses local embeddings.
- An old website batch can lose its audio after queue replacement and cleanup; its answers can still be submitted.
- Cleanup reports removed bytes plus current GCS and BigQuery storage. Soft-deleted GCS bytes remain until retention expires.
- Cloud writers share a GCS lock. After an interrupted run, confirm no app or BigQuery job is still writing before removing a stale `.publication.lock` object.
- Do not rerun publication just to retry cleanup; run `cleanup` directly.
- Current code expects candidate media/source fields. Reference ordering also needs the `display_order` column. Migration SQL is in [structs/](structs/); production has already been migrated.

## Run checks

```powershell
.\osa_anurans_app\.venv\Scripts\python.exe -m pytest osa_anurans_app/tests -q
.\osa_anurans_app\.venv\Scripts\python.exe -m ruff check osa_anurans_app/src osa_anurans_app/tests
```

- Tests use small test embeddings and fake cloud clients; they do not write production data.
- Source starts in [src/cli.py](src/cli.py), [src/pipeline.py](src/pipeline.py), and [src/species.py](src/species.py).
