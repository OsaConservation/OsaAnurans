# MLP probe experiments

Extend the existing **Probe experiments** console action and `probe-experiments` command. Compare seven configurations on one frozen benchmark. Keep the production classifier, candidate generation, cloud data and production model pointer unchanged.

## 1. Define the comparison

| Trial ID | Trainable layers | Objective | Manifold Mixup | MultiMix |
|---|---:|---|---|---|
| `species-bce` | 1 | Masked species BCE | No | No |
| `mlp` | 2 | Masked species BCE | No | No |
| `mlp-both` | 2 | Masked species BCE | Yes | Yes |
| `mlp-hierarchy` | 2 | Focal Tree-Min | No | No |
| `mlp-both-hierarchy` | 2 | Focal Tree-Min | Yes | Yes |
| `mlp-vpu` | 2 | Basic variational PU | No | No |
| `mlp-pu-mlc` | 2 | Full PU-MLC with Mixup consistency | No | No |

- Preserve the existing linear baseline. Remove `taxonomy-bce` from new experiments. The two MLP hierarchy rows cover Focal Tree-Min. Exclude the old linear hierarchy trials and optional plain Tree-Min sweep from this comparison. Preserve saved runs.
- Compare the first two rows for depth and compare both mixers together against the plain MLP. Compare hierarchy against BCE with mixing off and with both mixers on. These comparisons cannot isolate each mixer or separate the hierarchy head from its objective.
- Compare both PU trials with the plain MLP and each other. Follow [the PU plan](classifier-vpu.md) for Option A sampling, skipped batches and losses. Sections 3–5 describe supervised mixing and losses. PU-MLC has its own consistency term.
- In `osa_anurans_app/src/model/probe_experiments.py`, replace the trial-to-gamma mapping and positional slicing with explicit architecture, output scope, objective and mixer settings. Use those settings in fold fitting, target construction, scoring, reporting and fold-model reload. The current checks against the name `species-bce` would misclassify every new species-only MLP.

## 2. Match the probe and freeze the benchmark

1. Follow [Ku et al., Hierarchy-Aware Representation Learning for Bio-acoustic Data](https://openreview.net/forum?id=BKu3bEhZzA). Use the layout supplied by the user for all six MLP trials. Map the frozen Perch vector to 1024 units, apply ReLU, then map to one logit per output. Apply independent sigmoids for scoring.
2. Both mixers consume the same post-ReLU representation. Check layer shapes and parameter counts against this specification.
3. Reuse the runner's annotation snapshot, embedding configuration, recording assignments, development folds and locked holdout. Preserve compatible saved holdouts. Fit preprocessing and determine supported species within each training partition. Keep every window from a recording together. Exclude validation and test clips from every mixing pool.
4. Share species order, training examples, batch order, optimizer settings, update budget and stopping policy across comparable fits. Use separate reproducible random streams for initialization, shuffling and each mixer. Save seeds, settings and fold-specific exclusions. Track actual updates and runtime so extra synthetic examples are visible.
5. Extend the training path in `multilabel_train.py`. Its current objective callback receives final logits, too late for hidden-state mixing. Allow the experimental model to expose intermediate activations and run the remaining layers after interpolation. Keep the existing linear training defaults and verify baseline parity.

## 3. Construct targets before mixing

Use the existing consensus and `taxonomy.py` rules. Preserve present, absent and unknown. Species BCE uses only species columns. For hierarchy fits, project [hierarchy.json](hierarchy.json) onto the fold's supported species and include their genera and families. Exclude the synthetic root. Save the node order and paths.

For each original clip, a group is present if any modeled descendant is present, absent if every modeled descendant is absent, and unknown otherwise. Derive these labels on each original clip before any interpolation. Two clips may both have a known genus even when they have different known species.

**Fixed supervision rule** — For each mixed example and each output independently, retain supervision only if every original clip with positive weight has a known label for that output. Use the same convex weights for the representation and target. A zero-weight clip contributes nothing. Even a tiny positive weight counts. Never substitute absence for unknown or redistribute weight among known clips.

| Original targets | Weights | Mixed supervision |
|---|---|---|
| Present, absent | 0.7, 0.3 | 0.7 |
| Present, unknown | 0.7, 0.3 | Masked |
| Absent, unknown | 1, 0 | 0 |
| Present, absent, unknown | 0.5, 0.49, 0.01 | Masked |

Keep the mask separate from target values. Check contributor membership before rounding weights. Test each branch against direct computation from the original labels.

## 4. Train with parallel mixing

### Method and scope

[Moummad et al., Mix2, §§II–III and Table I](https://storage.googleapis.com/lacuna-pdfs-lunar-airport-385023/pdfs/fe/5f/fe5f47689a1d3f6bae5c90499facfe4c1ad3df8b7afe8c94aedd5c166497e354.pdf) choose one augmentation per step. Full Mix2 selects input Mixup 25%, Manifold Mixup 50% and MultiMix 25% of the time. Their two-embedding-method ablation reached 58.0% overall macro F1 versus 56.6% without mixing. Full Mix2 reached 60.8%. These are AnuraSet results with a trainable MobileNetV3-Large.

Keep the seven Osa trials. Use frozen five-second Perch features and the Ku probe. Omit input Mixup, spectrogram masking and waveform shifts. Use both enabled branches on every combined step. This parallel design differs from the paper's random selection. Follow its mixed-only training for augmented trials, with no separate clean loss. Unaugmented controls train on original clips.

### Training procedure

1. Apply the paper's 100 epochs, batch size 128, AdamW, initial learning rate 0.01 and weight decay 0.000001 across the experiment matrix. Follow the [released training schedule](https://github.com/ilyassmoummad/Mix2/blob/main/train.py) with epoch-wise cosine decay. Keep these settings local to experiments. Verify linear baseline parity separately under identical settings.
2. **Manifold Mixup.** Follow the specified bottleneck analysis in [Verma et al.](https://proceedings.mlr.press/v97/verma19a.html). Mix only at the bottleneck, using Beta(2, 2) instead of Mix2's default. Pair examples by random batch permutation, draw one coefficient per pair and use it for both activations and targets. Run the remaining layers on the mixed activations. Record self-pairs separately.
3. **MultiMix.** Follow the authors' [argument defaults](https://github.com/ilyassmoummad/Mix2/blob/main/args.py) and [sampling procedure](https://github.com/ilyassmoummad/Mix2/blob/main/train.py). Draw 128 independent Dirichlet vectors over the actual batch, with concentration 0.2 per clip. Multiply the same weight matrix into the original final hidden representations and known targets, applying the strict mask separately. Pass the synthetic representations through the classifier.
4. **Parallel branches.** Start from the same original batch with shared weights. MultiMix always receives unmixed final hidden vectors. Neither branch consumes the other's output. Use one backward pass and at most one optimizer step per batch. Skip steps with no retained targets and record the missed update. Do not substitute clean training or resample clips silently.
5. **Coverage audit.** Replay the fold's batch masks before fitting. Dense MultiMix retains only outputs known across the whole batch. All 128 synthetic rows share that intersection. Report retained entries by branch, species, rank and fold, empty batches, singleton batches, self-pairs and actual updates. Distinguish hierarchy-only supervision from species supervision. Keep intermittent mixers eligible with a warning. Exclude a configuration from ranking if any outer fit had zero updates or any enabled mixer never produced a supervised mixture of distinct clips across all outer fits. Preserve available descriptive metrics for excluded models. Intersect assessed pairs only across eligible configurations and seeds. Report effective batches, examples, folds and fits, retained target percentages and weighted loss shares in `mixing.csv`. Raise sparse coverage before changing batch size or sampling.
- **Coverage check before training** — Replay planned training batches using masks alone. Report original and retained target counts by species, rank and fold, mixed rows with any supervision, and batches with none. Repeat during fitting. Flag a trial with no effective mixing as unevaluable for the augmentation question. Surface sparse coverage before changing sampling or batch size. Keep the fixed mask throughout.

## 5. Adapt the objectives

- For species BCE, apply binary cross-entropy with logits to retained targets in the full interval from zero to one. Average over supervised entries. Skip empty loss terms and avoid an optimizer update when the entire step has no supervision.
- For Focal Tree-Min, retain gamma 2 and the existing fitted tree. Apply **masked-tree extrema** during training. Exclude unknown nodes from both extrema for each example before computing the loss. For each supervised node, take the minimum sigmoid score along its ancestor path including itself for the positive term, and the maximum across its subtree including itself for the negative term. Use stable logit-space extrema and log probabilities. See [Li et al., §3.2.1](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Deep_Hierarchical_Semantic_Segmentation_CVPR_2022_paper.html).
- For each retained target y, use y times the positive focal term plus (1 − y) times the negative focal term. Verify hard-label parity at zero and one. Test that changing a masked child logit cannot change the loss of a fractional genus target and that the masked logit receives zero gradient. Use the full fitted tree for inference.

### Parallel weighting

Average the retained loss entries separately within each branch. When both branches have supervision, assign 2/3 to Manifold Mixup and 1/3 to MultiMix. This adapts the paper's relative selection probabilities to simultaneous losses. If only one branch has retained targets, give it 100% of the weight. If neither does, skip the optimizer step. Determine availability by target count, even when the loss is zero. Log and test all four cases.

## 6. Evaluate, save and verify

Run three matched training seeds per configuration on the same folds. Report mean and standard deviation of development macro F1 and macro AP across seeds, with per-species F1 alongside positive recording counts. Use nested recording-grouped CV within each outer training partition to learn thresholds for fold F1. Report which species are scorable. The paper's frequency bins count overlapping AnuraSet segments and do not define rarity in Osa. Keep the holdout locked throughout development.

1. Run all seven trials on identical development folds. Disable mixing and training-only stochastic layers for scoring. Use sigmoid scores for species BCE and both PU trials and ancestor-path minima for hierarchy. Retain raw hierarchy scores for diagnostics and close positive calls upward.
2. **Select the configuration with the highest mean development macro AP across three seeds.** For each seed, pool out-of-fold predictions and calculate AP per species on the same assessed pairs across configurations and seeds. Average equally across scorable species, then average the three seed scores equally. Require all three scores and sufficient common coverage. Save per-species AP, precision at K, recording support, missing predictions and coverage denominators. Report group metrics separately.
3. Stop the runner after saving the development ranking, leading configuration and both figures in §7. Preserve the benchmark, seed list and out-of-fold predictions so additional configurations can join the comparison. Defer final classifier choice, refitting, final thresholds and holdout evaluation to a later milestone.
4. Under `outputs/probe-experiments/<experiment-id>/`, extend `comparison.csv` and per-trial reports with mixer settings, coverage, branch losses, effective updates, parameter counts and timing. Keep benchmark, fold, prediction and selection artifacts. Align CLI, console, pipeline and app README descriptions with the seven rows and remove stale trial options.
5. Extend `tests/test_probe_experiments.py` with deterministic tiny embeddings and a two-branch taxonomy. Check all seven configurations, output dimensions, strict masks, repeated contributors, empty intersections, fractional losses, finite gradients, recording isolation, reproducibility and fold-model reload parity. Verify the ranking with hand-calculated seed scores and assert that final fitting and holdout scoring are never called. Verify CLI and console dispatch the same matrix. Run the app test suite and Ruff before a real benchmark.

## 7. Generate two graphs per experiment run

Save both figures beside `comparison.csv` automatically for CLI and console runs. Print their paths at completion. Use development out-of-fold species metrics only. Label both figures with the experiment ID and explain that points or bars show three-seed means and whiskers show ±1 standard deviation across seeds.

- **`overall-metrics.png`** — Draw two horizontal bars per model for macro AP and macro F1. Use distinct colors, a shared legend, numeric labels and a 0–1 scale. Order models by descending mean macro AP to match the ranking.
- **`per-class-f1.png`** — Create one subplot per model in the same order. Title each panel with the model name. Plot one horizontal point and whisker per species, using identical species IDs, row order and 0–1 F1 scale in every panel. Use the overall chart's F1 color. Size the grid and figure dynamically so future configurations and longer species lists remain legible.

Save out-of-fold calls using each fold's training-only thresholds and the applicable hierarchy decoding. For each seed, pool these calls across folds on common assessed pairs, calculate F1 per species and average equally across scorable species for macro F1. Save seed values, means, standard deviations and coverage alongside AP. Render both figures from these saved metrics. Keep unavailable scores visibly marked as N/A and distinguish them from measured zeros.

Test that both images render without a display, contain every model, and reproduce the saved values and ordering. Include missing scores, true zeros and an additional model in the fixtures. Check label legibility on a seven-model example.

Completion requires a reproducible seven-row comparison and both graphs, with effective augmentation distinguished from zero retained supervision. Keep production model discovery, `latest.json` and the candidate queue unchanged.
