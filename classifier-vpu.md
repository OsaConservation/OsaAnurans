# PU trials in the seven-probe comparison

Compare `mlp-vpu` and `mlp-pu-mlc` with `mlp` on the existing development benchmark. Reuse MLPProbe unchanged. Frozen Perch vectors pass through a 1,024-unit linear layer, ReLU, then a linear layer with one logit per supported species. Score with independent sigmoids. Replace the standalone `mlp-manifold` and `mlp-multimix` trials in future runs. Keep both combined-mixer trials and preserve all saved runs. See the [seven-trial matrix](classifier.md).

## Option A chosen for both PU trials

Use the plain MLP's training windows for each fit. Require at least one known target among fitted species. For each species, U includes every window in the batch, including consensus positives, confirmed absences and unknowns for that species. P contains only its consensus positives. This keeps the input data comparable across objectives while retaining the selection bias of similarity and uncertainty sampling.

## Option B deferred for a future experiment

Keep P unchanged and broaden U to include never-assessed embedded windows from each fit's training recordings. Continue including positives in U. Exclude validation and holdout recordings at every fold level. This could better represent the soundscape while changing the training distribution and potentially the update budget.

Before trying Option B, agree on sampling weights, batch composition and update budget. Freeze sampled window IDs and seeds per fit. Allow fully unknown windows into mixed batches with real positives. Audit which windows actually contribute to updates because batches without positives are skipped. Compare against Option A on the same development folds.

## Confirmed design

- `mlp-vpu` uses the basic variational loss. `mlp-pu-mlc` adds rebalancing, adaptive temperature and Mixup consistency. Compare these two to measure the combined effect of the additions. Keep both existing supervised mixers off.
- Use the [authors' COCO example](https://github.com/TAKELAMAG/PU-MLC) as a starting point with gamma 0.55 and alpha 1. Osa's positive-label retention rate is unknown. Follow the [released loss](https://github.com/TAKELAMAG/PU-MLC/blob/main/src/loss_functions/vpu_loss.py) by detaching population-standard-deviation temperatures and rebalancing weights while retaining gradients through pseudo-labels. Floor temperatures at 1e-6. Mix frozen embeddings across batch halves with one Beta(0.3, 0.3) draw. Omit an odd middle window from consistency only.
- For both PU trials omit all loss terms for species with no confirmed positives in the batch. Skip the entire optimizer update when no species contributes. Test both cases, including the consistency term. Count singleton positives separately because the basic loss has zero gradient when U and P are the same singleton.

## Implementation

1. Extend Trial in `probe_mixing.py` with an explicit objective and serialize it in the experiment manifest. Register both species-only MLP trials with both existing mixers off. Dispatch through `probe_experiments.py` and TrainingStep using the existing experimental fit loop. Check every hard-coded trial count in CLI, console, README, reports, plots and tests.
2. Keep the original three-state targets for support checks, fold construction, nested threshold fitting and evaluation. Retain the benchmark's positive and negative recording requirements for comparability. Only the training loss discards negative status. An absent-only window still contributes to U. Never add a negative BCE term to this trial.
3. Implement [Yuan et al., §III.A, equations 7–8](https://arxiv.org/pdf/2306.16016#page=3). For each contributing species compute log(mean(sigmoid(logits over U))) minus mean(logsigmoid(logits over P)). Use logsumexp of logsigmoid minus log of the U count for the first term. Sum species terms as in equation 8. The basic trial omits the consistency term. Negative loss values are valid.
4. For `mlp-pu-mlc`, use [§III.B–C, equations 9–11](https://arxiv.org/pdf/2306.16016#page=4). Scale logits in both terms by dividing by min(alpha × within-batch species logit standard deviation, 1), guarded against zero. Multiply only the unlabeled term by the species mean probability raised to gamma. Add the paper's consistency loss with weight 1. Verify the implementation against the authors' method before claiming replication.
5. Replay the actual batches for every outer and inner fit. Replace BCE known-entry counts for this objective with per-species P and U counts, missing-positive steps, degenerate batches and effective updates. Verify runtime counts against preflight. Flag unsupported fits before ranking. Preserve existing mixer eligibility checks for the other rows.
6. Match initialization, shuffle order for shared examples, three seeds, grouped folds, preprocessing, AdamW, cosine schedule, 100 epochs and batch size 128. Save pool membership, objective settings, counts, runtime and parameter count. Confirm no validation or holdout recording enters either pool, including inner fits.

## Evaluate and verify

- Rank by mean three-seed development macro AP on common assessed pairs. Report paired differences against plain MLP by seed and species, precision at K, nested-threshold macro F1, recording support and missing coverage. Include both rows in both existing figures. Report any change to the original seven-trial comparison denominator.
- Check a two-window example with probabilities 0.8 and 0.2 and only the first positive. The basic loss is log(0.5) − log(0.8). Changing the second target from absent to unknown must leave loss and gradients unchanged for a fixed batch. Test multiple simultaneous positives, empty P, extreme logits, singleton batches and deterministic fold-model reload.
- Run app pytest and Ruff, then a tiny seven-trial benchmark. Verify exact trial IDs in both entry points, saved predictions and plots. Stop at development ranking. Leave holdout scoring, production pointers, candidate generation and cloud data untouched.
