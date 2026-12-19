# El Silencio external benchmark for probe experiments

**Decisions updated 18 December 2026.** Evaluate all seven configurations on both the Osa holdout and El Silencio in an explicit evaluation run. Use the same 21 development-only fits and CV thresholds for both panels. Development macro AP still determines `selection.json`. Reserve fresh, unseen recordings for independent final validation after using either panel for model development.

## Intended workflow

1. Use `F:\Acoustics\Silencio` as the read-only source root for the labeled [El Silencio MT v1 release](https://zenodo.org/records/17064353). Discover WAVs recursively under `audio\`. Keep the separate unlabeled collection out of this benchmark and both PU pools.
2. Register the audio once in a dedicated [INFERENCE.MD](INFERENCE.MD) dataset workspace. Audit identity, overlap with Osa, taxonomy and annotation coverage before spending time generating embeddings.
3. Freeze a benchmark version containing the audio inventory, class mappings, window targets, coverage evidence and exclusions. Populate the workspace cache once per compatible embedding configuration.
4. Complete the normal seven-trial development experiment. Freeze the models and thresholds for external scoring using Osa development data alone.
5. With one registered El Silencio benchmark, **Probe experiments** continues after CV to evaluate both panels. Use `--development-only` to stop at ranking, `--external PATH` to select a specific frozen benchmark, or `--evaluate EXPERIMENT` to finish a saved run without repeating CV.
6. Repeat with another experiment by selecting the same benchmark version. Reuse the audio and matrices. A corrected annotation file creates a new target version without embedding the audio again.

See the [app README](osa_anurans_app/README.md#osa-and-el-silencio-benchmarks) for the registration, cache and evaluation commands. The inventory check found 769 one-minute recordings and one 59-second recording, giving 9,240 windows. Positive windows numbered 223 DENMIC, 360 ENGPUS, 487 LEPFRA and 58 DENEBR. The 34 rows with missing audio and six invalid intervals were all outside ANU.

## 1. Establish what can actually be evaluated

On 18 December 2026 the local `audio\` tree contained 770 WAVs, including nested paths such as `audio\H23\H23\H23_20230423_171500.WAV`. The root contains `strong_labels.csv`, `taxonomy_dict.csv` and `annotations.csv`. Use `strong_labels.csv` as the event source and `taxonomy_dict.csv` for names. Use `annotations.csv` only for cross-checks to avoid counting events twice. The [release description](https://zenodo.org/records/17064353) lists seven sites with 110 one-minute WAVs each. Expect 770 recordings and **9,240 windows if all are exactly 60 seconds and distinct**. Verify decoded frame lengths, hashes, archive contents and counts. Reconcile discrepancies before freezing the inventory. Discover audio from the inventory, including recordings without annotation rows.

The published [taxonomy dictionary](https://zenodo.org/records/17064353/files/taxonomy_dict.csv?download=1) contains eight ANU entries. Comparing it with `specieslist.csv` and the modeled species in local benchmark `20261217T194407Z-b26ecd87` gives this preliminary crosswalk. It establishes potential overlap only. Check actual event counts and each model's saved outputs on every run.

| Source code | Identification | Planned treatment |
|---|---|---|
| DENMIC | Dendropsophus microcephalus | Exact name and ID match |
| ENGPUS | Engystomops pustulosus | Exact name and ID match |
| LEPFRA | Leptodactylus fragilis | Exact name and ID match |
| DENEBR | Source says Dendropsophus ebbrecatus. Osa says Dendropsophus ebraccatus. | Include as Dendropsophus ebraccatus |
| BOAPUG, SCIROS, ELAPER, RHIHUM | Other identified anurans | No output in that benchmark. Retain in coverage reports |

Use the Osa spelling for every mapped species in targets and reports. Preserve the original spelling in the crosswalk alongside source group, code and Osa ID. Flag genuine identity conflicts separately from spelling differences. The local strong-label table contains 143 DENMIC, 431 ENGPUS, 47 LEPFRA and 43 DENEBR event rows. These are box counts, not positive-window counts.

### Fixed evaluation rules

- **Exhaustive annotation.** Assume full annotation for all labeled El Silencio recordings and mapped species. Every window without a matching event is negative, including windows in files with no annotation rows. Record this as a benchmark assumption specific to El Silencio. Missing tables or broken file joins are validation errors.
- **Development-only refits.** Train one fresh model for each configuration and each of the three existing seeds on all Osa development recordings, for 21 planned fits. Learn each model’s thresholds from that configuration and seed’s pooled out-of-fold development scores and targets. Never fit thresholds on in-sample predictions, the internal holdout or El Silencio. Keep fold models for CV diagnostics.
- **Padded windows count.** Include every final window in primary metrics. Keep the standard wrapped audio for embedding and the logical five-second window ID. Match events only over the original source interval ending at the last real sample boundary. For a 12-second file the final window covers source time [10, 12) for labels. A call at 1 second heard again through wrap padding creates no event there. A real call at 11 seconds makes the final window positive.

## 2. Use one workspace per external dataset

Follow the directory contract in INFERENCE.MD. Use `osa_anurans_app/outputs/inference-datasets/ElSilencio/` initially. A dataset may live on another drive. Keep SWIFT19 and later AnuraSet in sibling workspaces, each with its own dataset identity.

| Relative path | Contents |
|---|---|
| `dataset.sqlite` | Dataset UUID, remappable audio roots, source metadata, recordings, windows, embedding configurations, matrix checksums and row mappings |
| `embeddings/perch_v2/<embedding_config_id>/<recording_id>.npy` | One validated matrix per recording and configuration |
| `benchmarks/<version>/` | Immutable manifest, file hashes, normalized events, taxonomy crosswalk, assessment coverage, keyed targets, exclusions and checksums |
| `runs/<run-id>/` | Existing standalone inference outputs, including clip predictions and activity reports |
| `runs/<run-id>/evaluation/` | External evaluation manifest, preflight, predictions, coverage, metrics and figures |

Use one registration, cache and read path for standalone inference and evaluation. Extend `inference_inputs.py` and `inference.py` with the planned dataset mode. Share frame preparation, alignment checks and `EmbeddingStore.read_batch`. Keep metadata such as site and local start time separate from audio identity. Missing activity metadata should be reported without silently removing a labeled recording from the benchmark. The SWIFT19 cache migration remains an independent compatibility test.

### Enforce separation in both directions

- Resolve absolute paths, symlinks and Windows junctions before any write. Reject a workspace, cache or source root that aliases or overlaps an active inbox, active embeddings/windows, production runs or another dataset. Allow the designated sibling under `outputs/inference-datasets`. Refuse broad active imports that would recursively ingest registered external roots. Record protected roots and source hashes outside the active catalog so future imports can check them.
- Require an explicit workspace and verify its UUID. Never fall back to `outputs/catalog.sqlite` or search by configuration ID across workspaces. Keep active-only **Inference on unseen corpus** unchanged. Missing external data must fail locally.
- Compare source hashes and recording/window IDs against the active corpus, references, original experiment splits and available training provenance before registration and again before scoring. Detect renamed copies. Check decoded audio or source lineage for re-encodes and extracted clips where possible. File hashes alone cannot rule them out. Block unresolved collisions and report the affected IDs for adjudication. Do not silently trim a frozen test set.
- External data never enters `audio-inbox`, active SQLite tables, annotation snapshots, reference imports, training support, threshold CV, either PU pool, mixer batches, expert suggestions, similarity or uncertainty sampling, cloud publication or cleanup. Keep Option A unchanged. No external ground truth becomes an annotation vote. Do not call the active importer or publish a classifier pointer.

## 3. Prevent shuffled or mismatched embeddings

1. Preserve existing recording hashes and `audio.recording_windows` IDs, source sample bounds and `5s-stride5-wrap-v1`. Keep dataset identity outside those IDs so duplicates can be detected across datasets. Record the exact backend, preprocessing, embedding configuration and dimension.
2. Derive a canonical ordered window list per recording by source start sample. Pair each prepared frame with its window ID before embedding. Preserve those keys through batching and reassemble by key if workers finish out of order. Validate returned row counts per batch. Never align by directory listing, annotation order, filename alone or completion order.
3. Within the workspace require one mapping per configuration and window, and one window per matrix and row index. Check recording ownership, relative matrix path, contiguous zero-based indexes and the exact expected window at every index. Reject missing, repeated, extra or foreign rows. Keep source bounds separate from playback offsets.
4. Stage each matrix and its ordered mapping. Validate finite floating-point values, exact shape and readability. Bind the matrix digest to the ordered window IDs, configuration and source hash in a trusted manifest. Commit ready status only after the file is durable and SQLite mappings commit. Reject stale or partial files. Resume only incomplete recordings. A shape check alone cannot detect two equal-sized matrices being exchanged.
5. During cache-only preflight verify every selected recording and digest before scoring the first batch. Do not start Perch, repair caches or silently omit misses. Read by explicit mapped row. Keep window IDs alongside predictions and join targets uniquely by dataset version, window ID and species ID. Check both unmatched directions. A differently ordered target table must produce identical metrics.
6. Verify first-build alignment independently with deterministic frame signatures in fixtures and a small direct re-embedding check on real source windows during cache construction. Hashes protect against later changes but cannot detect an originally misordered matrix. Subsequent evaluation must generate zero embeddings.

## 4. Translate El Silencio annotations once

- Read [strong_labels.csv](https://zenodo.org/records/17064353/files/strong_labels.csv?download=1). Resolve `file_name` and `site` to exactly one registered recording. Cross-check `date`. Join `group` and `label` to `Group` and `Label` in the dictionary. Preserve original row numbers and source values. Report missing files, ambiguous matches, invalid intervals, duplicate boxes and unknown labels.
- Use `begin_time_s` and `end_time_s` relative to source audio. Retain frequency and percentile fields for audit. Compare decimal times against exact source sample boundaries. Reject reversed, zero-length and out-of-range events for inspection.
- Treat intervals as half-open. A mapped event is positive wherever its start precedes the window end and its end follows the window start. A call from 4.9 to 5.1 seconds marks both windows. One ending at 5.0 marks only the first. Combine repeated calls into one presence per species and allow simultaneous species.
- Store one binary target per window and mapped species. Assign 1 for any positive-duration overlap with a real source event and 0 otherwise. Keep contributing event IDs and a padding flag. A crossing event may support two windows with the same event ID. Other taxa and unsupported model outputs do not create targets.
- Freeze the target digest separately from the audio and cache digests. Verify positives plus negatives equal the full window count per mapped species. Report those counts, padded windows, distinct recordings and sites before inspecting predictions.

## 5. Integrate with the seven-probe experiment

1. Pin a **completed** experiment by ID and checksums of `benchmark.json`, splits, target arrays, taxonomy, settings and seeds. Require the exact trial identities in [classifier.md](classifier.md). An older seven-row run with standalone mixers is a different matrix. Preserve historical runs.
2. Reuse `probe_experiments.py` for development-only refits. Freeze the model artifacts and CV threshold provenance before scoring either panel. Preserve production discovery and the original split assignments.
3. Reuse the experimental scoring path for plain sigmoid scores, hierarchy projection and upward closure of calls. Preserve raw hierarchy scores. Report species-level results on comparable outputs. Keep missing predictions unavailable. A missing threshold precludes binary metrics for that output. Report ineligible configurations and missing seeds explicitly across all seven rows.
4. Freeze and report the intersection of assessed, supported pairs across eligible configurations and all three seeds. Show the full denominator and each reason for exclusion. Require both positive and negative support for comparative species metrics. If the intersection is empty, stop with a coverage report. Keep unsupported outputs out of macro averages.
5. For each seed pool external windows, compute per-species AP, precision at 20 with the actual denominator, precision, recall and F1. Average species equally, then report mean and standard deviation across the three seeds. Add site and recording support, paired differences against `mlp` and site breakdowns. Seed variation describes model variation, not uncertainty across independent field sites.
6. Save keyed predictions, `coverage.csv`, `per_species.csv`, `comparison.csv`, both existing plot formats and a run summary under the external workspace. Label every figure with dataset version and experiment ID. Include all seven rows with reasons for N/A. Preserve development ordering. Record hashes, test exposure history, cache hits, misses and generated counts. Never overwrite development metrics, plots or selection.

## 6. Add AnuraSet later

Repeat registration through reporting in a new workspace. Only the source inventory, annotation reader, coverage evidence and species crosswalk should vary. Normalize each release to the same recording, timed event, assessed interval and species tables. Keep dataset-specific interpretation in the reader.

The local `C:\Acoustics\AnuraSET` contains `raw_data`, `annotations.csv`, `strong_labels` and `weak_labels.csv`. Start from original recordings. Reconcile the consolidated timed annotations with individual strong-label files on a sample and choose one authoritative source. Avoid double counting. Confirm suffix meanings such as `PHYSAU_M`, site naming, official splits, assessment scope and taxonomic overlap before freezing. Never expand recording-level weak labels into five-second truth or reuse pre-cut three-second embeddings as five-second vectors. If the species intersection is empty, report that result and leave any alternate evaluation task for a separate decision.

## 7. Delivery order and acceptance tests

1. **Workspace and isolation.** Verify shared dataset registration and cache-only inference with a tiny fixture. Snapshot active catalog membership, embedding mappings, unseen recordings, candidate IDs, production pointer and active import roots before and after. Compare logical state and use fake cloud clients that fail on writes. Test an attempted future active import of protected audio.
2. **Alignment.** Use two equal-length recordings with distinct known vectors, reversed processing order, repeated filenames and shuffled labels. Verify exact expected scores. Swap matrices, permute rows, change one index, corrupt a value, change configuration and interrupt a write. Each invalid cache must fail before scoring. Verify relocation, resume and reuse by a second model.
3. **Label audit.** Test crossing and boundary-touching calls, simultaneous species, duplicate boxes, recordings without boxes, Osa spelling for DENEBR, and real versus wrapped calls in padded tails. Check that every mapped pair has a binary target and every padded window is retained. Verify source intervals against saved window IDs and labels.
4. **Evaluation.** Run a synthetic seven-trial, three-seed benchmark with known metrics. Prove external IDs never reach any fit, PU pool, threshold calculation or candidate sampler. Changing only external labels must leave weights, thresholds, predictions and development selection identical. Repeat from cache and compare results by key.
5. **Real release.** Reconcile the inventory and coverage audit, then run the fixed external benchmark. Require zero cache misses, zero generated embeddings at scoring time and no changes to active data. Register a second tiny dataset with different label conventions to prove the same workflow can be reused independently.
