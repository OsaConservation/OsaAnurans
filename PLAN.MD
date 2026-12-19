# OsaAnurans field validation and active learning plan

Keep the existing active learning (AL) annotations for training. Establish an independent sample of field audio for validation and a separate, locked sample for final testing. Prioritize this benchmark before investing further in classifier architecture experiments.

This is a proposal. The sampling units, sample sizes, acquisition percentages and deployment criteria remain open for discussion.

## Recommended sequence

1. Keep all existing AL annotations and document their provenance.
2. Define the deployment population and reserve independent recording groups, preferably including newly collected audio.
3. Draw a random pilot sample of 1,000 five-second windows, or equivalent complete blocks if the ecological objective requires them.
4. Have experts assess every target species in each sampled window.
5. Evaluate the current best multilabel classifier on the pilot.
6. Compare field results with existing cross-validation results, using comparable metrics and label definitions.
7. Use observed prevalence, clustering and annotation effort to design a larger representative benchmark and a weighted rare-species supplement.
8. Lock the final test set before further model optimization. Keep the pilot in development or validation if it influenced decisions.

## Decisions to make before sampling

What should the deployed model measure?

- **A. Window classification.** Identify every five-second window containing each species.
- **B. Detection over time.** Determine whether a species was audible during a recording, hour or night.
- **C. Calling activity.** Estimate how calling activity changes over time.
- **D. Ecological occurrence.** Estimate site-level occurrence, occupancy and biodiversity.

For B, C or D, consider randomly sampling complete recording blocks for exhaustive annotation. Retain five-second labels within blocks so the same effort can support both window-level and downstream evaluation. Match block duration and repeated visits to the ecological question. An acoustically silent species can still occupy a site. Occupancy inference requires a design that accounts for imperfect detection.

Define the target population, too. Possible targets include all audio from the Osa Conservation monitoring network, future recordings at existing sites, previously unseen sites on the Osa Peninsula, or a specific season or time of night. Ideally report future performance at existing sites and generalization to new sites separately.

## 1. Why active learning complicates validation

Active learning deliberately searches for informative examples. The distribution of annotated audio can diverge from the distribution encountered in deployment.

| Annotation source | Potential selection bias |
|---|---|
| Template references | Clear, characteristic vocalizations |
| Embedding similarity | Calls acoustically similar to known examples |
| Uncertainty sampling | Difficult or ambiguous examples |
| Previous classifier predictions | Examples recognizable by earlier models |
| Expert selection | Interesting or readily identifiable calls |

A random 80/20 split of these annotations inherits the selection process on both sides. It estimates performance under the selected distribution $P_{AL}(X,Y)$. Deployment performance depends on $P_{field}(X,Y)$, where $X$ represents audio and $Y$ represents species labels.

Bias can go in either direction. Similarity sampling may make classification look artificially easy. Uncertainty sampling may make it look artificially difficult.

Recording-level splits help prevent leakage between related windows. Keep them for internal development, multilabel training and probe experiments. Even nested cross-validation on selected examples cannot by itself recover the field distribution.

## 2. Separate training, validation and testing

| Dataset | Sampling strategy | Purpose |
|---|---|---|
| Training | Active learning within the development pool | Fit classifiers and compare probes internally |
| Field validation | Representative field sampling | Select models, calibrate scores and tune thresholds |
| Field test | Independent representative field sampling | Estimate final deployment performance |
| Optional spatial test | Entirely unseen sites | Estimate transfer to new locations |

Partition raw recording groups before drawing evaluation windows. Permanently exclude protected groups from training, reference selection and AL acquisition. Keep validation and test groups disjoint. Freeze the model, thresholds, calibration and aggregation rules before opening the final test results.

## 3. Build a representative field sample

### Reserve independent recording groups

Independent and identically distributed (IID) windows are difficult to obtain in ecological audio. Nearby recordings often share callers, weather and background sounds. Aim for a probability sample representative of deployment, with independence assessed at the recording-group level.

Select groups without consulting model scores, embeddings or whether particular windows have annotations. Verify that protected groups have never contributed to training or reference selection. If previous AL rounds already used the historical corpus extensively, fresh recordings offer a cleaner sampling frame. Simply taking leftover unlabeled windows can inherit AL selection bias.

Consider grouping by site, recorder and date, or by complete site-night across recorders that hear the same animals. Keep adjacent files from the same calling event together. For future deployment, reserve later dates. For spatial transfer, reserve entire sites.

| Example group | Partition |
|---|---|
| Site A, night 01 | Training |
| Site A, night 02 | Training |
| Site A, night 03 | Validation |
| Site A, night 04 | Test |
| Site B, night 01 | Training |
| Site C, all nights | Spatial generalization test |

See [Roberts et al. (2017), Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881).

### Draw five-second windows or complete blocks

Randomly sample eligible audio from the reserved population. For performance per unit of recorded time, give each eligible five-second window an equal chance of inclusion or account for unequal probabilities at every sampling stage.

- Preserve silence, rain, wind, insects, birds, overlapping choruses, distant calls, low signal-to-noise vocalizations and windows with no target species.
- Avoid species balancing, confidence filtering and removal of uninteresting recordings from the representative sample.
- If 95% of deployment windows contain no target species, expect roughly 95% of the representative sample to have none.
- Consider proportional stratification across sites, months and hours. Record inclusion probabilities and use design weights for disproportionate sampling.

### Annotate every target species

The AL interface asks whether a particular species is present. The evaluation interface should ask which target species are audible and require an explicit assessment of each.

| Window | AGACAL | LEPSAV | SMIPHA | Other targets, summarized |
|---|---|---|---|---|
| 001 | Present | Absent | Absent | Absent |
| 002 | Absent | Absent | Absent | Absent |
| 003 | Present | Present | Absent | Absent |
| 004 | Absent | Unsure | Present | Absent |

Store one assessment per species and window, including overlapping calls. A blank or unassessed species remains unknown. Require confirmation before interpreting an unselected species as absent.

- Hide model predictions and sampling reasons from annotators.
- Allow repeated playback and spectrogram inspection.
- Preserve unsure labels as unknown. Report the amount of unresolved audio and how it affects metric denominators.
- Have a second expert independently annotate a subset. Adjudicate disagreements and document unresolved cases.

## 4. Plan for rare species

| Field prevalence | Expected positives in 5,000 windows | Windows for 100 expected positives |
|---:|---:|---:|
| 10% | 500 | 1,000 |
| 5% | 250 | 2,000 |
| 1% | 50 | 10,000 |
| 0.1% | 5 | 100,000 |
| 0.01% | 0.5 | 1,000,000 |

At 0.1% prevalence, even 10,000 windows yield only 10 positives on average. Counts are expectations. A hundred positive windows from one calling event provide less independent evidence than a hundred positives spread across sites and nights.

## 5. Combine a random benchmark with a weighted supplement

### A. Permanent representative benchmark

Use the random sample to estimate natural prevalence, field performance, false positives per recording hour, missed detections, calibration and performance under realistic background conditions. It can also reveal vocalizations that the acquisition system systematically overlooks.

### B. Stratified probability sample for rare species

Freeze a classifier and score a separate held-out recording pool. For a given species, divide windows into mutually exclusive score intervals. Draw a random sample within each interval. The following allocation is illustrative. Scores need not be calibrated probabilities.

| Score interval | Available windows | Randomly annotated | Weight |
|---|---:|---:|---:|
| [0.00, 0.10) | 900,000 | 500 | 1,800 |
| [0.10, 0.30) | 70,000 | 300 | 233.3 |
| [0.30, 0.50) | 20,000 | 300 | 66.7 |
| [0.50, 0.70) | 7,000 | 300 | 23.3 |
| [0.70, 0.90) | 2,500 | 300 | 8.3 |
| [0.90, 1.00] | 500 | 300 | 1.7 |
| **Total** | **1,000,000** | **2,000** | |

High-score strata can yield many more positives per annotation. Every eligible window must retain a nonzero selection probability, including very low scores. Without coverage of low scores, false negatives and recall cannot be reliably estimated.

For simple random sampling within stratum $h$, let $N_h$ be its population size and $n_h$ its sample size. Use exact inverse inclusion probabilities for calculations. The table rounds weights for display.

$$
w_i = 1 / p_i = N_h / n_h
$$

For a fixed threshold, sum weights over windows with each combination of expert label and predicted label.

$$
\widehat{TP} = \sum_i w_i\,\mathbf{1}(y_i=1,\ \hat{y}_i=1)
$$

Calculate weighted false positives, false negatives and true negatives similarly. Estimate precision as weighted TP divided by weighted TP plus FP, and recall as weighted TP divided by weighted TP plus FN.

Use the pilot to allocate effort where it reduces uncertainty. A few missed calls in a large low-score stratum can dominate the recall estimate. Report insufficient evidence when estimates are unstable. If combining samples across species or sampling stages, calculate the actual inclusion probability for each window before pooling. Keep results separate until that design is established.

Related work includes [Kossen et al. (2021), Active Testing: Sample-Efficient Model Evaluation](https://arxiv.org/abs/2103.05331) and [Detecting and reducing heterogeneity of error in acoustic classification](https://doi.org/10.1111/2041-210X.13967).

## 6. Budget annotation effort and quantify uncertainty

| Phase | Random windows | Audio duration | Purpose |
|---|---:|---:|---|
| Pilot | 1,000 | 1 h 23 min | Estimate prevalence, clustering and effort |
| Initial benchmark | 5,000 | 6 h 57 min | Evaluate common species |
| Expanded benchmark | 10,000 | 13 h 53 min | Improve precision and coverage |
| Targeted supplement | Adaptive | Variable | Evaluate rare species |

Durations are rounded playback times. Budget additional time for repeat listening, full species assessment and adjudication.

Approximate 95% margins of error for 80% recall under independent, equally weighted positive examples follow the normal approximation.

| Independent positives | Margin of error in percentage points |
|---:|---:|
| 25 | ±15.7 |
| 50 | ±11.1 |
| 100 | ±7.8 |
| 250 | ±5.0 |
| 500 | ±3.5 |

Temporal clustering and unequal weights can increase uncertainty. For field reporting, use confidence intervals that reflect the sampling design, such as a bootstrap resampling independent sites or site-nights within strata. Report counts of independent groups as well as windows.

## 7. Assess deployment performance

Report per-species metrics alongside any aggregate F1 score.

| Metric | Field interpretation |
|---|---|
| Precision | What fraction of reported detections are genuine? |
| Recall | What fraction of audible occurrences are detected? |
| PR-AUC | How well does the model rank occurrences above background across thresholds? |
| False positives per hour | How much erroneous detection activity will deployment produce? |
| Calibration | Do predicted probabilities match observed occurrence rates? |
| Site-night sensitivity | Is the species detected when it calls during a monitored night? |
| Site-night specificity | Are false reports avoided when the species is inaudible throughout the monitored night? |

Distinguish classifier probabilities from normalized candidate queue ranks. Assess calibration on representative labels. Evaluate temporal aggregation on complete held-out periods.

### Why false positives per hour matter

Consecutive non-overlapping five-second windows produce 720 predictions per hour per species. For entirely negative audio, expected false positives per hour equal 720 times the false-positive rate.

| Specificity | False positives per negative hour | Per 24 negative hours |
|---:|---:|---:|
| 99% | 7.2 | 172.8 |
| 99.9% | 0.72 | 17.28 |
| 99.99% | 0.072 | 1.73 |
| 99.999% | 0.0072 | 0.17 |

False detections accumulate across recorders and species. Compare single detections with rules requiring multiple supporting detections over time. Tune rules on validation data and assess the chosen rule on complete held-out periods.

## 8. Measure the value of existing AL annotations

### A. Are the annotations correct?

Draw a probability sample of existing AL annotations. Have an independent expert reassess each species-window pair without seeing the original answer. Consider stratification by species, present or absent answer, similarity or uncertainty selection, annotator, acquisition round and original consensus strength.

Report disagreement and adjudicated error rates by group. Weight the overall audit back to the AL annotation population if sampling was disproportionate. This audit estimates label quality within the acquired pool. The field benchmark measures generalization.

### B. Does more AL data improve generalization?

Train the same classifier architecture on 5%, 10%, 25%, 50%, 75% and 100% of accumulated AL annotations. Evaluate each model on the same independent validation sample. Where reliable timestamps or round identifiers exist, reconstruct a chronological learning curve as well.

Check which species show diminishing returns, whether recent labels improve performance, where more diverse recordings are needed and whether internal cross-validation gains transfer to field audio.

### C. Is AL more efficient than random sampling?

| Model | Training data |
|---|---|
| A | Initial seed annotations |
| B | Seeds plus random annotations |
| C | Seeds plus AL annotations |
| D | Seeds plus a mixture of AL and random annotations |

Draw random training examples from development audio only. Hold architecture, embeddings, optimization and evaluation data constant. Compare equal numbers of species-window decisions and equal human annotation time. Exhaustive annotation may take longer than answering one targeted question. A historical learning curve alone cannot establish the advantage over random acquisition.

## 9. Experiment with random exploration during training

Similarity sampling can repeatedly surface familiar vocalizations. The classifier may become confident about known calls while missing unfamiliar ones. Uncertainty sampling can also overlook confident errors.

One proposed experiment reserves 15% of the training queue for uniform random exploration and keeps 85% for the existing adaptive similarity and uncertainty strategy. Preserve the current allocation within that 85%. Compare alternative proportions using independent validation data.

Look for unfamiliar call types, geographic variation, unusual conditions, confident false negatives and missing background sounds. Keep all exploration inside the development pool.

## 10. Integrate evaluation into OsaAnurans

Extend existing recording and window identities, cached embeddings, annotation provenance, candidate publication and multilabel training. Maintain a permanent partition manifest linked to sampled windows.

Suggested fields include `recording_id`, `window_id`, `site_id`, `recording_date`, `partition`, `sampling_stratum`, `inclusion_probability`, `sampling_seed` and `benchmark_version`. Proposed partitions are `development`, `field_validation`, `field_test` and `spatial_test`.

1. **Reserve recording groups.** Enforce exclusions in training, reference selection and candidate generation, including when reusing saved classifiers. Preserve existing model-specific test exclusions.
2. **Generate evaluation samples.** Support reproducible random and stratified probability sampling. Save the sampling frame, group assignments, stratum sizes and frozen scoring model where applicable.
3. **Collect evaluation annotations.** Provide blinded, exhaustive multilabel assessment. Isolate evaluation answers from normal annotation refresh and expert-annotation merging to prevent training leakage.
4. **Evaluate saved models.** Produce field metrics, confidence intervals and validation learning curves. Record the model, benchmark version, thresholds and aggregation rules with each report.

Keep recording-level cross-validation for development. Use the locked test for the final deployment estimate. If test results guide further optimization, reserve fresh independent data for the next final evaluation.
