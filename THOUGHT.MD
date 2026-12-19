# Using El Silencio and AnuraSet for OsaAnurans

**Start with external evaluation.** Reserve independent partitions in both datasets before using any examples for training. Evaluate the existing Osa-only classifier on the external development partitions, then test whether adding external data improves performance on representative Osa validation audio.

This proposal complements [the field validation and active learning plan](PLAN.MD). The primary goal remains a deployable classifier for Osa. The proposed experiments, partitions and label rules are open for discussion. All example performance numbers below are hypothetical.

## 1. What each dataset offers

| Property | OsaAnurans | El Silencio | AnuraSet |
|---|---|---|---|
| Country | Costa Rica | Colombia | Brazil |
| Reported overlap with Osa | Target species | Partial | None |
| Annotated audio | Growing | 12.8 hours | 26.87 hours |
| Annotation strategy | Active learning (AL) and expert labels | Strong temporal annotations | Expert temporal annotations |
| Main training opportunity | Learn local calls | Add positives from other populations | Mine hard negatives and test transfer learning |
| Main evaluation opportunity | Estimate field performance | Test geographic generalization | Test specificity on unfamiliar frogs |

[El Silencio](https://github.com/redecoacustica/elsilencio-dataset) contains 770 one-minute AudioMoth recordings from seven Colombian sites, with approximately 15,000 annotated bounding boxes across four taxonomic groups. Recordings focus on dawn and dusk.

[AnuraSet](https://www.nature.com/articles/s41597-023-02666-2) contains 1,612 one-minute recordings covering 42 anuran species from two Brazilian biomes.

Together they provide almost 40 hours of annotated tropical soundscapes. Verify species overlap against the exact dataset versions and Osa target list, including synonyms and taxonomic revisions.

Three questions guide the work.

- **Generalization.** Can the model recognize familiar species in unfamiliar environments?
- **Specificity.** Can it avoid confusing unfamiliar frogs with Osa target species?
- **Transfer learning.** Can supervision from other anurans improve Osa classification or reduce local annotation effort?

## 2. El Silencio as an external geographic benchmark

Train on Osa alone. Evaluate the same frozen classifier on independent Osa recordings and on El Silencio recordings for shared species. Compare performance across populations, call variants, acoustic communities, background noise, recording conditions and annotation protocols.

| Illustrative species | Osa average precision (AP) | El Silencio AP | Difference |
|---|---:|---:|---:|
| A | 0.91 | 0.88 | −0.03 |
| B | 0.94 | 0.42 | −0.52 |
| C | 0.78 | 0.75 | −0.03 |
| D | 0.89 | 0.21 | −0.68 |

In this example, inspect errors for B and D. The model may rely on local insects, recorder characteristics, co-occurring species or particular environmental conditions. Geographic variation in the calls themselves may also matter.

AP depends on prevalence. Examine label coverage, prevalence, recall at fixed thresholds, false positives per hour and representative recordings before attributing a gap to geography. Report how many independent recordings and sites support each estimate.

If species coverage permits, reserve entire Colombian sites for final evaluation. Use separate development sites for exploratory comparisons and training experiments. Preserve the Osa-only baseline for a final comparison. Once Colombian data enter training, describe subsequent results as generalization to held-out Colombian sites, distinguishing them from transfer without Colombian training data.

## 3. AnuraSet as a test of unfamiliar species

AnuraSet provides an open-set recognition challenge. A Brazilian frog outside the target taxonomy may sound similar enough to trigger an Osa detector. On a window verified to contain no Osa targets, the desired result is that every detector stays below its deployment threshold.

For each Osa species, measure the following.

- False detections per verified negative recording hour.
- Maximum score and the full score distribution.
- Percentage of eligible windows exceeding the frozen threshold.
- Brazilian species associated with false detections.

Build a cross-species table. Each cell below is the illustrative percentage of windows containing the indicated Brazilian species that trigger an Osa detector.

| AnuraSet species | Osa detector A | Osa detector B | Osa detector C |
|---|---:|---:|---:|
| Brazilian frog A | 0.2% | 12.4% | 0.1% |
| Brazilian frog B | 0.1% | 0.3% | 8.7% |
| Brazilian frog C | 0.4% | 0.1% | 0.2% |
| Brazilian frog D | 16.3% | 0.8% | 0.3% |

Inspect audio before attributing a trigger to a particular species. Overlapping calls, insects or background noise can explain the association.

**Verify target absence before counting false positives.** Disjoint published species lists alone cannot establish absence. Check geographic ranges, synonyms, annotation completeness and ambiguous audio. When absence remains uncertain, report trigger rates separately. A purely negative sample cannot estimate recall for Osa species or deployment precision in Osa.

## 4. Four ways to train with AnuraSet

### A. Mine hard negatives

Start here. A hard negative is a verified absence that the classifier finds easy to mistake for a target call.

1. Extract Perch embeddings from the AnuraSet development partition.
2. Score them with the Osa classifier.
3. Select high-scoring species-window pairs.
4. Verify target absence and record the evidence.
5. Add each verified pair as a negative, leaving unassessed species unknown.
6. Retrain and measure changes in Osa recall, false positives and calibration.

| Example recording | Target | Model score | Verified label |
|---|---|---:|---|
| Brazil_001 | AGACAL | 0.97 | Absent |
| Brazil_002 | LEPSAV | 0.91 | Absent |
| Brazil_003 | SMIPHA | 0.89 | Absent |

The existing masked multilabel loss supports individual negative labels. Experiment with controlled quantities. Too many Brazilian negatives may overwhelm local positives, reduce recall, distort calibration or teach geographic shortcuts.

### B. Train with auxiliary species

Retain Brazilian species as additional targets. For example, 30 Osa species plus 42 distinct Brazilian species would yield 72 outputs. A shared hidden layer could learn features useful for pulse repetition rate, dominant frequency, harmonics, frequency modulation, call duration and temporal structure. Retain the Osa outputs for deployment.

The architecture determines whether this can work. With frozen Perch embeddings and an independent multilabel linear probe,

$$
\hat{y} = \sigma(Wx+b)
$$

each species has its own classification weights. Under independent binary cross-entropy, Brazilian labels provide no direct gradient to Osa weights when Osa targets are masked. The encoder is frozen too.

With a multilayer perceptron (MLP),

$$
h = \mathrm{ReLU}(W_1x+b_1), \qquad
\hat{y} = \sigma(W_2h+b_2)
$$

the hidden layer is shared. Brazilian labels can change features used by Osa outputs. Whether that improves local performance is an experimental question.

| Architecture | How external supervision can affect Osa predictions |
|---|---|
| Frozen Perch and independent linear outputs | Auxiliary labels alone have no direct effect on masked Osa outputs |
| Frozen Perch and linear probe with verified negatives | Negative labels update Osa weights directly |
| Frozen Perch and shared MLP | Auxiliary labels update shared hidden weights |
| Fine-tuned Perch | External labels can change the encoder |
| Trainable shared representation with dataset-specific heads | Each dataset can update shared features |

### C. Transfer a pretrained MLP

Train an MLP on AnuraSet embeddings, retain its hidden weights, replace the output layer and train on Osa. Compare random initialization, AnuraSet pretraining followed by Osa training, and joint training on both datasets. Perch may already encode much of the transferable information, limiting the additional benefit.

### D. Fine-tune Perch

Longer term, test whether adapting the encoder with all three datasets improves discrimination between acoustically similar frogs. This requires more computation, tuning and implementation work. It also creates risks of overfitting and catastrophic forgetting. First establish the performance of frozen-embedding approaches.

## 5. El Silencio as additional training data

Map verified shared-species positives to their existing Osa targets. Prioritize species with few positive recordings, little geographic coverage, variable calling behaviour or poor transfer across Osa sites.

| Illustrative species | Osa positive recordings | El Silencio positive recordings | Combined |
|---|---:|---:|---:|
| A | 8 | 42 | 50 |
| B | 120 | 15 | 135 |
| C | 4 | 68 | 72 |

A and C would be especially informative. Colombian examples may improve recognition of varied calls. They may also reduce performance on Costa Rican populations, a phenomenon called negative transfer. Compare per-species changes on independent Osa validation data.

## 6. Test taxonomic transfer

Check which genera and families the datasets share. Even without shared species, related frogs may provide useful auxiliary supervision. The following hierarchy illustrates the idea and requires verification against the actual species lists.

```text
Anura
├── Hylidae
│   ├── Boana
│   │   ├── Osa species
│   │   └── Brazilian species
│   └── Dendropsophus
│       ├── Osa species
│       └── Brazilian species
└── Leptodactylidae
    └── Leptodactylus
        ├── Osa species
        └── Brazilian species
```

Test a shared MLP with family, genus and species prediction heads. One candidate objective is

$$
L = L_{\mathrm{species}} + \lambda_g L_{\mathrm{genus}} + \lambda_f L_{\mathrm{family}}
$$

Brazilian annotations could help train features for shared groups, especially for rare Osa species. Define how unknown labels propagate before training. A known species presence supports its genus and family. One species absence cannot establish genus absence.

Compare against ordinary joint species classification. Related species can have divergent calls, while unrelated species can sound similar. This comparison isolates the additional value of taxonomic supervision.

## 7. Keep complementary benchmarks

| Benchmark | Data | Question |
|---|---|---|
| Internal development | Recording-grouped cross-validation on Osa AL labels | How well does the classifier learn acquired examples? |
| Field performance | Independent probability sample of Osa audio | How well will it perform in deployment? |
| Spatial transfer | Entirely unseen Osa sites | Does performance transfer within the region? |
| Geographic transfer | Shared species in El Silencio | Does it recognize other populations? |
| Open-set specificity | Verified negatives in AnuraSet | Does it confuse unfamiliar frogs with target species? |

The external benchmarks expose failure modes that may be scarce in local validation audio. Neither replaces the independent Osa field test.

## 8. Proposed ablation study

| ID | Training data | Probe |
|---|---|---|
| E0 | Osa only | Linear |
| E1 | Osa only | MLP |
| E2 | Osa and shared El Silencio species | Linear |
| E3 | Osa and AnuraSet hard negatives | Linear |
| E4 | Osa, shared Colombian positives and Brazilian hard negatives | Linear |
| E5 | Osa and shared El Silencio species | MLP |
| E6 | Osa and AnuraSet hard negatives | MLP |
| E7 | Osa and auxiliary AnuraSet species | MLP |
| E8 | AnuraSet pretraining followed by Osa training | MLP |
| E9 | Joint training on all three datasets | MLP |
| E10 | Joint training with auxiliary taxonomic losses | MLP |

Use the same protected validation partitions, matched seeds, comparable training budgets and a consistent threshold selection procedure. Document extra pretraining cost. Choose models primarily by representative Osa validation performance. Keep final tests locked until choices are frozen.

Record Osa macro AP, per-species AP, recall and precision, false positives per hour, rare-species performance, calibration and variation across seeds. Also record El Silencio shared-species performance and AnuraSet false positives per verified negative hour.

## 9. Methodological decisions before integration

### Preserve unknown labels

| Example source | Osa species A | Shared species B | Brazilian species C |
|---|---|---|---|
| Osa | Present | Unknown | Unknown |
| El Silencio | Unknown | Present | Unknown |
| AnuraSet | Unknown | Unknown | Present |

Use the existing masked multilabel loss. Convert unknowns to absences only when the annotation protocol or independently established biological evidence supports the decision.

### Align temporal labels

Process original recordings through the same five-second extraction and Perch embedding pipeline used for Osa. Map temporal annotations to source windows. Agree on rules for partial overlaps, short fragments, boundary-crossing calls, overlapping vocalizations, uncertain labels and incomplete annotation coverage. Match the intended definition of an Osa positive.

### Protect evaluation data

- Reserve evaluation recordings before training or mining. Keep complete recordings together and prefer independent sites where feasible.
- Restrict hard negative mining to development audio. Preserve dataset, site, recording, annotation and partition provenance.
- Keep final tests out of augmentation, model and threshold selection.
- Investigate whether either external dataset contributed to pretraining the specific Perch checkpoint before claiming the recordings were entirely unseen.

### Control imbalance

At twelve non-overlapping five-second windows per complete minute, AnuraSet contributes 19,344 windows and El Silencio another 9,240 before exclusions. These counts describe windows, not independent observations or exhaustively labeled negatives. Compare dataset-balanced minibatches or explicit loss weights to control the contribution of external audio.

## 10. Suggested priorities

| Priority | Action | Expected value |
|---|---|---|
| 1 | Establish representative Osa validation and test sets | Essential |
| 2 | Evaluate the Osa-only model on shared El Silencio species | Very high |
| 3 | Measure unfamiliar-species triggers on AnuraSet | Very high |
| 4 | Add shared El Silencio positives | High |
| 5 | Introduce verified AnuraSet hard negatives | High |
| 6 | Test an MLP with auxiliary species | Promising |
| 7 | Test taxonomic transfer | Research opportunity |
| 8 | Fine-tune the underlying Perch encoder | Longer-term research |

## Research question

**Can active learning combined with cross-domain transfer learning reduce the local annotation effort required to develop geographically robust anuran classifiers for passive acoustic monitoring?**

OsaAnurans supplies actively acquired local labels. El Silencio provides other populations of shared species. AnuraSet adds acoustic and taxonomic diversity from unfamiliar species.

Repeat matched comparisons at 5%, 10%, 25%, 50% and 100% of the Osa annotation budget. Use the same local subsets across methods at each budget. Track both species-window decisions and human time, including external label verification. Define the required field performance before comparing learning curves. Estimate how much local effort each approach saves in reaching that target and report when the target is never reached.
