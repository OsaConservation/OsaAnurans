# Reusable embeddings for standalone inference

## Goal

Register external audio datasets once, generate missing embeddings once per compatible configuration, and rerun inference with saved classifiers. Keep each external dataset separate from the corpus used for active learning.

SWIFT19 is the first migration. The existing `outputs/inference/SWIFT-unseen/` run contains 90 NumPy matrices, about 67 MB in total, and an `embedding_rows.csv` mapping for 10,879 clips. The current inference command does not discover embeddings from previous standalone runs.

## Dataset workspace

A dataset workspace is a directory for that dataset's catalog, embeddings, and inference results. It can live inside the repository or on another drive. For SWIFT19, use `C:\OsaAnurans\osa_anurans_app\outputs\inference-datasets\SWIFT19\` as the initial location.

```text
inference-datasets/
  SWIFT19/
    dataset.sqlite
    embeddings/
      perch_v2/<embedding_config_id>/<recording_id>.npy
    runs/
      <run-id>/
        clip_predictions.csv
        calling_activity.csv
        graphs/
          <species_id>.png
          Overall.png
        run_summary.json
```

Keep source audio in place. Store audio roots and relative paths in the dataset catalog so a moved root can be remapped without changing recording identities. The catalog also tracks source metadata, window bounds, and matrix row mappings. Inference can read a saved classifier from the app's `outputs/runs/` directory.

The interactive **Inference on unseen corpus** menu continues to select from the active-learning catalog at `outputs/catalog.sqlite`. Dataset registration, cache import, and standalone inference write to the selected dataset workspace. Adding external audio to the active-learning corpus requires a separate, explicit import.

## Implementation

1. **Register a dataset.** Add an explicit CLI action that accepts one or more audio roots or a CSV manifest. Discover supported files recursively and deduplicate by the app's content-derived recording ID. Record site and start time from explicit metadata when supplied. Otherwise retain the existing filename timestamp convention and site fallback to the filename prefix before the first underscore. Flag conflicting metadata for identical audio.
2. **Populate the embedding cache.** Add an explicit CLI action that generates only missing embeddings for the selected model's embedding configuration. Reuse the app's five-second window and Perch preprocessing code. Validate expected window IDs, row count, feature dimension, and matrix readability before marking a recording ready. Stage writes so an interrupted recording can be retried without losing completed entries.
3. **Run inference from the dataset.** Add `--dataset-dir PATH` as an input mode to the existing `inference` command. Retain the existing model, selection, output, and reporting options. Default dataset outputs to a fresh directory under `runs/`. Add `--cache-only` to preflight every eligible recording, report missing or incompatible embeddings, and fail before scoring if the selected cache is incomplete. This mode must never start Perch.
4. **Reuse the cache across models.** A classifier with the same embedding configuration reads the existing matrices and applies its own saved thresholds. A classifier with a different embedding configuration uses a separate cache namespace. Site and timestamp corrections affect reports and graphs without invalidating embeddings. Reporting-only changes can rebuild graphs from saved clip predictions.
5. **Record provenance.** Save the dataset identity, model run, embedding configuration, thresholds, and cache hit and miss counts in each run summary. Keep the clip CSV and activity outputs traceable to the recording and window IDs in the dataset catalog.

## Migrate SWIFT19

1. Add an explicit cache import from `osa_anurans_app/outputs/inference/SWIFT-unseen/`. Use its run summary for the embedding configuration and its saved clip metadata to recover recording and window identities. Resolve relative matrix paths in `embedding_rows.csv` against that run directory.
2. Validate all 90 matrices and their mappings to 10,879 clip rows before committing the imported entries. Preserve the original run.
3. Rerun the same classifier in cache-only mode. Require 90 cache hits, zero embeddings generated, and the same window IDs and predictions. Then verify that a second compatible classifier can reuse the same cache.

## Verification

- Verify that a renamed copy of a recording reuses its content identity and that changed audio gets a new identity.
- Check that cache-only inference rejects a missing, corrupt, or incompatible matrix before scoring. Verify that an interrupted embedding pass can resume from its completed entries.
- Verify that changing site metadata affects the activity figures while preserving cached vectors.
- Compare the active-learning catalog and its unseen recording membership before and after dataset registration, cache import, and inference.
