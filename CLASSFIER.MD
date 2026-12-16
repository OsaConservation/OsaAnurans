# Probe experiments implementation plan

Add a standalone **Probe experiments** action to the app menu and a `probe-experiments` CLI command. Use the active-learning annotations and existing Perch embeddings to train and compare lightweight probes. Save results under `outputs/probe-experiments/<experiment-id>/`, outside the production model directory. Keep experiment runs out of production model discovery and candidate generation. The workflow must leave `latest.json` and the active candidate queue untouched.

Each probe should output an independent score for every modeled species, so several species can be present in the same clip.

## 1. Build a shared benchmark

- **Freeze the inputs.** Pin the annotation snapshot, embedding configuration, species list, and recording split. Preserve `present`, `absent`, and `unknown` as distinct states. Save the benchmark definition so a later probe can join the same comparison.
- **Use recording-grouped CV.** Give every trial the same outer holdout and development folds. Fit preprocessing, sample unlabeled examples, and generate augmentations inside each fold's training partition. If comparing against an existing production run, reuse its saved holdout when compatible.
- **Establish baseline parity.** First reproduce the current linear probe with masked binary cross-entropy on the frozen benchmark. Compare its scores and metrics against the existing training path. Add a one-hidden-layer MLP with the same loss as the control for architecture and augmentation experiments.

## 2. Add trial configurations in stages

| Trial | What it tests |
|---|---|
| Linear probe · masked BCE | The current baseline on the experiment splits. |
| Shallow MLP · masked BCE | Whether one hidden layer improves on the linear probe. |
| Hierarchy-aware MLP · masked BCE | Whether a confirmed species hierarchy improves on the flat MLP. Use an input layer, a shared hidden layer, and species outputs. Start with an auxiliary group head using the same hidden layer so the species scores remain directly comparable. |
| Linear probe and shallow MLP · vPU | Whether a positive–unlabeled objective improves either architecture. Apply the binary vPU objective per species and keep confirmed negatives available for evaluation. [Variational PU learning](https://papers.nips.cc/paper_files/paper/2020/hash/aa0d2a804a3510442f2fd40f2100b054-Abstract.html) |
| Shallow MLP · input Mixup | Apply original pairwise Mixup at the probe input by interpolating frozen Perch vectors and label supervision. This fits the existing cache. Waveform Mixup would require embedding new audio mixtures and can be a later experiment. [Original Mixup](https://arxiv.org/abs/1710.09412) |
| Shallow MLP · Manifold Mixup | Interpolate the hidden activations of the shallow probe during training and compare against the same MLP with input Mixup. [Manifold Mixup](https://proceedings.mlr.press/v97/verma19a.html) |
| Shallow MLP · MultiMix | Interpolate multiple examples at the hidden layer. Save the mixing parameters and the number of generated examples per batch so the comparison is reproducible. [MultiMix](https://arxiv.org/abs/2311.05538) |

Run these as separate comparisons first. Combine hierarchy, vPU, and augmentation only after measuring the effect of each in isolation. Keep vPU's own regularization explicit in the trial settings so it's clear which augmentation a result includes.

## 3. Confirm methodological choices before implementing the affected trials

1. **Hierarchy.** Choose the grouping to test, such as taxonomic family or genus. Confirm how group targets should be derived when some species are unassessed. Any positive child supports a positive group label, but a group-level negative needs a defined rule for coverage of its children.
2. **vPU sampling.** Decide whether the unlabeled pool should come from unknown pairs in the annotated candidate set or from a broader sample of embedded clips from the fold's training recordings. Active learning deliberately selects clips, so those pools answer different questions. Start with pure vPU as its own trial. Adding supervised loss on confirmed negatives would be a separate variant.
3. **Mixup with partial labels.** Decide how to handle a species when only some source clips have known labels. A conservative first experiment would apply mixed supervision only where all contributing clips have known labels for that species. Report how much supervision this retains, particularly for MultiMix, before deciding whether to test a weighted-mask alternative.

## 4. Report results and verify isolation

- **Rank trials on development CV.** Report per-species and macro average precision on a common set of assessed pairs, with positive and negative recording counts and missing-score coverage. Also report precision among the top *K* assessed clips per species as a ranking measure relevant to candidate selection.
- **Keep threshold selection within training data.** Report threshold-dependent precision, recall, and F1 using thresholds fitted inside the relevant training partition. For the final trial, fit thresholds from development out-of-fold scores, refit on the development recordings, and evaluate once on the locked outer holdout. Treat vPU outputs as scores unless calibration is evaluated separately.
- **Save the evidence.** Write a `comparison.csv`, per-species and per-fold metrics, out-of-fold scores and targets, split assignments, effective thresholds, and trial settings. Include parameter counts and fit times to show what each improvement costs.
- **Verify isolation.** Test that no recording crosses a fold boundary, unknown targets contribute no supervised loss, and trial runs leave production model discovery and candidate generation untouched.

The first milestone is **linear versus shallow MLP on one frozen benchmark**, with a reproducible comparison report and a test proving that production candidate generation still selects the same model.
