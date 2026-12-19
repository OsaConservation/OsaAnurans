# Focal Tree-Min classifier implementation plan

Add **Probe experiments** to the console and a `probe-experiments` CLI command. The first milestone compares a multilabel Focal Tree-Min probe against the current masked binary cross-entropy (BCE) probe on the same frozen Perch embeddings and recording splits. Use [hierarchy.json](hierarchy.json) as the taxonomy. Store runs under `outputs/probe-experiments/<experiment-id>/`. Production model discovery continues to use its own run directory and pointer.

The bioacoustics paper motivates using hierarchy-aware objectives with frozen audio embeddings. Use Li et al., §3.2.1, equations 4–6, for the loss itself. The partial-label rules, dynamic species selection, and multilabel decoding below are project choices for the Osa annotation data. [Ku et al., Hierarchy-Aware Representation Learning for Bio-acoustic Data](https://www.dfki.de/en/web/research/projects-and-publications/publication/17699) · [Li et al., Deep Hierarchical Semantic Segmentation](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Deep_Hierarchical_Semantic_Segmentation_CVPR_2022_paper.html)

## 1. Resolve the run's taxonomy and modeled species

- Parse the top-level family list and its nested genus and species nodes. Reconstruct each leaf's binomial from genus plus epithet. For example, map the catalog ID `SCIELA` to `HYLIDAE / Scinax / elaeochroa`. Use the catalog's scientific-name mapping to resolve IDs. Normalize case and whitespace for matching while preserving the original names in reports.
- Use full taxon paths as node keys and stable catalog IDs for species outputs. Validate node shape, duplicate paths and ambiguous binomials. Report every requested or otherwise trainable species with a missing or ambiguous mapping and fail before fitting. Keep the family assignments exactly as supplied by the file. Use a synthetic root only for traversal.
- Build the requested species set from the annotation snapshot and its catalog mapping, with an optional run-level species allowlist or pause list. Apply the existing multilabel positive and negative recording support rules using each fit's training partition. Keep supported species and their ancestor paths. Record exclusions by reason, including paused species and insufficient support. If a run has no supported species, exit with a coverage report.
- Build the head from that induced tree on each fit. A species can enter once its mapping and recording coverage qualify, and a paused species can leave the next run while its annotations and embeddings remain available for future runs. Record the requested set, effective set, and node ordering per fit. Every fold's scoring artifacts identify unavailable species explicitly.
- Save a copy and checksum of the input taxonomy, the resolved species-to-path mapping, and the projected tree. Reload each experimental model using its saved node layout so changes to the taxonomy or species selection affect future fits.

## 2. Freeze inputs and derive partial targets

- Pin the annotation snapshot, embedding configuration, eligible windows, holdout, development folds, and random seeds. Reuse the current consensus labels. Present is `1`, absent is `0`, and ties, unsure-only votes, and unassessed pairs are unknown.
- Keep whole source recordings in one partition. Give all trials the same outer holdout and development folds. Reuse an existing model's recorded holdout when compatible. Fit any preprocessing and determine available outputs using training recordings only.
- For each genus or family on the induced tree, derive **present** if any modeled descendant species is explicitly present. Derive **absent** only if every modeled descendant species is explicitly absent for that window. Otherwise mark the group unknown. Group labels and metrics describe the modeled species set. Save that set with the group results, since pausing or adding a species can change their meaning.
- For example, with `Scinax boulengeri` and `Scinax elaeochroa` in the head, one confirmed presence makes `Scinax` present even if the other species is unassessed. One confirmed absence plus one unassessed species leaves `Scinax` unknown. Two confirmed absences make the modeled `Scinax` group absent.
- Keep all supervision at the window level. A presence in one sibling supplies evidence for the shared ancestor. Each sibling's own target still comes from its annotations.

## 3. Train with Focal Tree-Min

Use one linear head over each frozen Perch vector, with one logit per modeled species, genus, and family. Apply sigmoid to convert logits to scores. Each window can contain several positive species. Keep the synthetic root out of the head and the loss. Precompute ancestor and descendant index sets for the fitted tree, with each set including the node itself.

For a node `v`, let `s[v]` be its sigmoid score:

- **Known present.** Use `q_pos = min(s[u] for u in ancestors_or_self[v])`. The contribution is `-(1 - q_pos)^gamma * log(q_pos)`. A confidently predicted species still incurs loss when its genus or family has a low score.
- **Known absent.** Use `q_neg = max(s[u] for u in descendants_or_self[v])`. The contribution is `-q_neg^gamma * log(1 - q_neg)`. A confirmed absent group incurs loss when any modeled descendant has a high score. A confirmed absent leaf uses its own score.
- **Unknown.** Omit the node's loss term. Keep the full fitted paths in the min/max operations for supervised nodes. Under the target rules above, a positive node has known-positive ancestors and a negative group has known-negative modeled descendants.
- Start with `gamma = 2`, following Li et al. Select any alternative on development data. At `gamma = 0` the loss reduces to Tree-Min. Compute extrema on logits and use stable log-sigmoid expressions for the log terms. Average the summed loss by the number of known node targets and skip batches with zero supervision. Log supervised counts and mean loss by rank.

At scoring time, produce each node's hierarchy-consistent score as the minimum raw sigmoid score along its ancestor path, including itself. Export those scores as the primary outputs, with raw scores available for diagnostics. The scores satisfy child ≤ parent. When applying independently fitted thresholds, close the positive prediction set upward by including ancestors of every positive node. Preserve multiple positive branches in a window. Treat these scores as ranking scores until calibration has been evaluated.

## 4. Compare trials and report results

| Trial | Purpose |
|---|---|
| Current linear probe with masked BCE | Reproduce the existing species-only baseline on the frozen benchmark. |
| Taxonomy head with masked BCE | Control for extra genus and family outputs and targets. Match Focal Tree-Min's head, data, and score projection. |
| Taxonomy head with Focal Tree-Min | Primary experiment, with `gamma = 2`. |
| Taxonomy head with Tree-Min | Compare `gamma = 0` against `gamma = 2` after the primary comparison. |

- Match recording splits, species support rules, preprocessing, training budget, seeds, and stopping policy across trials. Score comparisons on the same assessed pairs with available predictions for every compared trial. Report the full assessed denominator and missing-score coverage as well.
- Select trials on development out-of-fold species macro average precision. Report per-species average precision and precision among the top *K* assessed clips for each species, plus positive and negative recording counts. Report genus and family metrics on the same derived targets for trials with those outputs. List groups and folds without enough assessed positives and negatives to score reliably.
- Fit thresholds within the training portion of any fold used to report threshold-dependent metrics. For the final selected configuration, derive thresholds from development out-of-fold scores, refit on all development recordings, and evaluate once on the locked holdout. Report precision, recall, and F1 at the relevant rank and use the same decoding policy during threshold evaluation and final scoring.
- Write the benchmark manifest, split assignments, hierarchy and node mappings, target coverage by rank, trial configurations, out-of-fold scores and targets, thresholds, per-fold and per-node metrics, fit times, parameter counts, and `comparison.csv`. Record both projected and raw scores for hierarchy trials. Save which species scored at each fold and why any scores are unavailable.
- Defer vPU, Mixup variants, and changes to probe depth until after this comparison so their effects can be measured separately.

## 5. Open methodological questions for later trials

1. **vPU sampling.** Should the unlabeled pool come from unknown window–species pairs in the annotated candidate set, or from a broader sample of embedded clips drawn from each fold's training recordings? Active learning deliberately selects which clips annotators see, so the two pools represent different distributions. Keep pure vPU as its own trial. A variant that also uses supervised loss on confirmed negatives would be a separate comparison.
2. **Mixup with partial labels.** How should a mixed clip contribute supervision for a species when only some source clips have known labels for it? One option is to keep mixed supervision only when every contributing clip has a known label for that species. Another is to weight supervision by the known contributors. Measure how much supervision the first option retains, especially for MultiMix, before deciding whether to compare it with a weighted mask.

Raise both questions with the user before implementing the affected trials.

## 6. Implementation order and acceptance checks

1. **Prepare the benchmark and taxonomy.** Validate the real hierarchy, map known catalog species, and verify that pausing a species removes its output and prunes any newly empty ancestor branches. Verify that the saved mapping permits model reload and exact interpretation of output columns.
2. **Build and verify targets and loss.** Use a small two-branch tree with hand-calculated positive minima and negative maxima. Test positive propagation, partial negatives, fully assessed negatives, multiple positive leaves in the same window, `gamma = 0`, extreme logits, and all-unknown batches. Check gradients reach the nodes selected by the extrema.
3. **Connect training and scoring.** Verify the masked BCE baseline on the experiment split, then run the matched taxonomy-head comparison. Check recording isolation, fold-specific species support, coherent projected scores and binary calls, and reproducible metrics from saved inputs.
4. **Verify workflow isolation.** Check that experiment runs write under `outputs/probe-experiments/` and that `latest.json`, production classifier discovery, and the active candidate queue retain their pre-run state.

The milestone is complete when the console and CLI can reproduce the Focal Tree-Min comparison from a saved benchmark and explain which taxa each fit modeled.
