# Shared representations of animal vocalizations

**Can independently trained bioacoustic foundation models recover a shared representation of animal vocalizations that generalizes across recording conditions and geographic regions while requiring fewer expert annotations?**

Start with frozen Perch, BirdNET and AVES embeddings. Measure how much structure they already share, then test whether extracting that structure improves species identification. A separate experiment can examine whether independent observations of the same call produce more robust representations.

This research proposal builds on the [field validation plan](PLAN.MD) and [external dataset experiments](THOUGHT.MD). Sample sizes, dimensions, pair definitions and objectives are proposals for discussion. Numerical examples illustrate possible outcomes.

## Recommended first experiment

1. Randomly select approximately 50,000 unannotated five-second development windows. Reserve independent evaluation groups first.
2. Extract Perch, BirdNET and AVES embeddings for the same source intervals. Record checkpoint versions, preprocessing and pooling decisions.
3. Match rows by window identity, verify temporal coverage and fit normalization using development audio.
4. Measure existing alignment against shuffled-pair controls.
5. Fit a 128-dimensional regularized generalized canonical correlation analysis (GCCA) representation.
6. Fit an orthogonal Procrustes alignment and average the aligned vectors.
7. Compare both with individual encoders, normalized concatenation and a prediction ensemble.
8. Train comparable linear probes on the existing Osa annotations. Apply the fitted transformations to labeled examples without refitting.
9. Evaluate on independent Osa, El Silencio and AnuraSet validation partitions. Preserve final tests for frozen decisions.
10. Examine whether better alignment predicts better biological performance, especially under geographic change and low signal-to-noise conditions.

This pilot can establish whether a more complex joint-embedding predictive architecture (JEPA) is worth developing.

## 1. The Platonic Representation Hypothesis in bioacoustics

The [Platonic Representation Hypothesis (Huh et al., 2024)](https://arxiv.org/abs/2405.07987) proposes that increasingly capable models converge toward shared representations of reality despite differences in architecture, data and training objectives.

```text
     Species, anatomy, physiology, behaviour, individual
               Temperature, distance, habitat
                            │
                    Recorded sound
             ┌──────────────┼──────────────┐
           Perch         BirdNET          AVES
             │              │              │
         Embedding      Embedding      Embedding
             └──────────────┼──────────────┘
                   Shared geometry?
```

All three encoders might capture dominant frequency, pulse repetition, harmonic structure, frequency modulation, rhythm, call duration, species identity, individual identity and acoustic scene composition. These properties may be distributed across different coordinates. How much structure can we recover across encoders?

## 2. What the JEPA theorem establishes

The October 29, 2026 preprint [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302) gives a conditional theorem. Whether existing Perch, BirdNET and AVES checkpoints meet its assumptions or already share a geometry is an empirical question.

Suppose two modalities render a world state $z$ through observation functions $g_1$ and $g_2$.

$$
x_1=g_1(z), \qquad x_2=g_2(z)
$$

Under the theorem's conditions, independently trained encoders can satisfy

$$
f_1(x_1)=Qf_2(x_2), \qquad Q^\top Q=I.
$$

An orthogonal transformation preserves geometry while changing coordinates. The idealized argument uses a finite world, injective observations, shared positive-pair structure, population optima and uniqueness up to orthogonal transformation. Whitening and an appropriate spectral gap play key roles in the JEPA result. See the [full paper and proofs](https://arxiv.org/pdf/2610.39302).

**Good views** observe the same underlying state with independent incidental variation, like separate photographs of one object. **Bad views** in the paper's terminology can arise from two corruptions of one observation that preserve the same background and camera artifacts. A model can exploit those shared artifacts.

The authors report a 42-fold improvement in samples needed to reach a particular alignment level relative to next-token prediction in their setting. The corresponding effect in bioacoustics remains unknown.

## 3. What counts as a good acoustic view?

Imagine synchronized recorders at 3, 10 and 25 metres from a calling frog. They observe the same event through different propagation paths, microphone responses, signal-to-noise ratios, reverberation, vegetation, local backgrounds and gain. Predicting one observation from another could reward features of the shared call.

| Candidate positive pair | Shared information | Proposed use |
|---|---|---|
| Same call on independent synchronized recorders | Exact vocalization | Direct field experiment |
| Same controlled playback at different locations | Exact source signal | Controlled experiment |
| Consecutive calls from one individual | Individual and call characteristics | Individual-level learning |
| Different individuals of one species | Species characteristics | Species identification |
| Same species in different countries | Geographic invariants | Transfer across populations |
| Same clean call in independent soundscapes | Source vocalization | Synthetic approximation |
| Two augmentations of one field recording | Call and recording artifacts | Baseline |
| One waveform through different encoders | Entire recorded scene | Encoder alignment |
| Arbitrary clips from one site | Environmental context | Habitat learning, potentially poor for species |

These pairings express different hypotheses. Nearby microphones can share noise and hear different species. Confirm synchronization, propagation delays and audibility of the focal event. Decide which biological state the model should preserve before declaring two observations equivalent.

## 4. Combining encoders and establishing baselines

| Approach | Relative complexity | Retrain foundation encoders? |
|---|---|---|
| Embedding concatenation | Low | No |
| Prediction ensemble | Low | No |
| Linear alignment | Low to moderate | No |
| Multi-view JEPA on cached embeddings | Moderate | No |
| Anuran-specific foundation model | High | Potentially |

OsaAnurans already has stable window identities, cached embeddings, annotation provenance and separate classifier training.

### Concatenation

Normalize each embedding block to control differences in dimension and scale, then train on $z=[z_P;z_B;z_A]$. This baseline lets the classifier exploit complementary information. A relevant precedent is [Acoustic Individual Identification of White-Faced Capuchin Monkeys Using Joint Multi-Species Embeddings](https://aclanthology.org/2025.acl-short.51/).

### Prediction ensemble

Train a classifier per encoder and combine species probabilities.

$$
p(y|x)=w_Pp_P(y|x)+w_Bp_B(y|x)+w_Ap_A(y|x)
$$

Compare an equal-weight average with weights learned on validation data. Check calibration and examine where errors differ. This establishes how much improvement is available through straightforward prediction averaging.

## 5. Measuring and recovering shared geometry

For each encoder $i$, construct a matrix $X_i$ with $N$ matched windows as rows and $d_i$ embedding coordinates as columns. The original dimensions can differ. Use unlabeled development audio to learn transformations and independent recordings to evaluate them.

### Centered kernel alignment (CKA)

Linear CKA compares representational geometry across models with different embedding dimensions. An illustrative result might look like this.

| Encoder | Perch | BirdNET | AVES |
|---|---:|---:|---:|
| Perch | 1.00 | 0.78 | 0.56 |
| BirdNET | 0.78 | 1.00 | 0.51 |
| AVES | 0.56 | 0.51 | 1.00 |

Perch and BirdNET would share more geometry in this example. AVES might carry complementary information. Evaluate separately on Osa, El Silencio, AnuraSet, known calls, background-only recordings, overlapping choruses and low signal-to-noise audio. Strong alignment could reflect shared weather or habitat cues.

### Orthogonal Procrustes alignment

Project to a common dimension and whiten using development data. With row vectors, align BirdNET to Perch by solving

$$
Q_B^*=\arg\min_{Q^\top Q=I}\|X_P-X_BQ\|_F^2.
$$

Repeat for AVES. Average in the common coordinate system.

$$
z_{\mathrm{shared}}=\frac{z_P+z_BQ_B+z_AQ_A}{3}
$$

Train a classifier on projected Perch embeddings, freeze it and evaluate it on projected Perch, aligned BirdNET and aligned AVES embeddings of unseen recordings. Successful transfer would support shared task-relevant geometry. Report performance in both transfer directions where feasible.

### Generalized canonical correlation analysis (GCCA)

Canonical correlation analysis identifies correlated directions in two datasets. GCCA extends the idea to multiple views. A regularized formulation learns a shared matrix $G$ and encoder-specific projections $W_i$.

$$
\min_{G,W_i}\sum_i\left(\|G-X_iW_i\|_F^2+\lambda_i\|W_i\|_F^2\right),
\qquad G^\top G=I.
$$

Compare shared dimensions of 32, 64, 128, 256 and 512 where supported by rank. For new audio, use the fitted projections and evaluate individual projected views and their average. This provides an inexpensive baseline for nonlinear alignment.

## 6. A multi-view bioacoustic JEPA

Keep the foundation encoders frozen initially. Train a small projector above each encoder to predict related representations.

```text
          Perch          BirdNET          AVES
            │               │               │
       Projector P     Projector B     Projector A
            │               │               │
           zP              zB              zA
            └───────────────┼───────────────┘
                   Cross-view prediction
                            │
                  Species classification
```

An initial projector could use a linear layer, normalization, GELU and a linear output with 128 dimensions. One experimental loss uses predictors $p_{ij}$ and stop-gradient targets.

$$
L_{\mathrm{pred}}=\sum_{i\ne j}\mathbb{E}\left[\|p_{ij}(z_i)-\mathrm{sg}(z_j)\|_2^2\right]
$$

Constant vectors can trivially minimize prediction error. Investigate whitening or explicit variance and covariance regularization to prevent collapse.

$$
L=L_{\mathrm{pred}}+\lambda_v L_{\mathrm{variance}}+\lambda_c L_{\mathrm{covariance}}
$$

This is an experimental objective. Flexible predictors may learn mappings between incompatible coordinate systems, so verify alignment before averaging outputs. A direct test of the paper's theory should follow its objective and assumptions separately.

The predictive stage can use unlabeled development audio when pair construction needs no species labels. Expert labels support downstream probes, evaluation and any supervised definition of positive pairs.

## 7. The limitation of processing one waveform three ways

Every encoder sees the same rain, insects, recorder noise, frequency response, reverberation and site characteristics. If all three encode rainfall accurately, alignment may preserve it even when it contributes little to identifying frogs.

Separate two questions.

1. Do independently trained encoders converge toward a common representation of recorded audio?
2. Can independent observations of vocalizations improve robustness to recording conditions?

The second question addresses field robustness more directly. The first can be studied immediately using existing recordings.

## 8. Synthetic observations from existing soundscapes

Mix a relatively clean reference call into independently sampled Osa, Colombian and Brazilian development backgrounds. Independently vary signal-to-noise ratio, microphone response, reverberation, propagation, gain, insects, rain and competing calls.

$$
x_1=h_1*s+n_1, \qquad x_2=h_2*s+n_2
$$

Here $s$ is the shared source, $h_i$ represents the acoustic path and recording response, $*$ denotes convolution and $n_i$ is the independently sampled background.

This approximates independent observations. Noise embedded in the source remains shared. A background may also contain meaningful calls. Training the model to discard those calls could hurt multilabel classification. Evaluate focal-call retrieval and recognition of overlapping species separately. Keep source calls and background recordings confined to their assigned partitions.

## 9. Geographic invariance with El Silencio

Pair verified examples of shared species from Costa Rica and Colombia. Habitat, location, equipment, individual, weather and local call variants can differ. This supervised or weakly supervised objective treats species identity as the shared state.

Decide whether advertisement, aggressive, release and distress calls should be grouped. Species-level invariance could erase useful call-type differences. Reserve independent sites to evaluate transfer and distinguish models trained with Colombian examples from Osa-only models.

## 10. Multiple biological representations

| Target | Preserve | Potentially vary across views |
|---|---|---|
| Acoustic event | Exact vocalization | Microphone and propagation |
| Call type | Vocalization structure | Individual |
| Individual | Caller identity | Call variation |
| Species | Species identity | Individuals and geography |
| Genus | Shared taxonomic traits | Species |
| Acoustic community | Community composition | Recording conditions |
| Habitat | Environmental characteristics | Individual events |

Features valuable for distinguishing individuals may be suppressed by a species objective. Rainfall may matter for ecological modelling. Consider a shared encoder with separate event, species and habitat projections, each trained with its own pair definition.

## 11. When could alignment improve accuracy?

- **Redundancy.** Similar information across encoders may allow compression with little accuracy change.
- **Complementarity.** Each model may retain distinct diagnostic features. Concatenation or ensembling could win.
- **Shared biology and different artifacts.** Alignment could improve robustness if biological traits are shared while incidental features differ.

One hypothetical pattern illustrates the third possibility.

| Information | Perch | BirdNET | AVES |
|---|---|---|---|
| Dominant frequency | Strong | Strong | Strong |
| Call rhythm | Strong | Strong | Strong |
| Species characteristics | Strong | Strong | Moderate |
| Recorder artifacts | Strong | Weak | Weak |
| Background insects | Weak | Strong | Moderate |
| Incidental noise | Moderate | Weak | Strong |

The opposite pattern is possible. All encoders might capture environmental noise while only one captures a rare frog's diagnostic feature. Compare shared features alone, encoder-specific residuals alone, shared features plus residuals and raw concatenation.

## 12. Four-stage research design

### Stage 1. Measure existing alignment

Compare Perch, BirdNET and [Earth Species Project AVES](https://github.com/earthspecies/aves). AVES uses HuBERT-based self-supervision, making it an interesting comparison with species-classification encoders. Consider general audio and speech encoders as additional controls.

Measure linear CKA, nearest-neighbour overlap, Procrustes error, regularized canonical correlations, cross-encoder classifier transfer and species retrieval. Include shuffled pairs and evaluate on independent recording groups.

### Stage 2. Compare representations

| ID | Representation |
|---|---|
| E0 | Perch |
| E1 | BirdNET |
| E2 | AVES |
| E3 | Normalized concatenation |
| E4 | Prediction ensemble |
| E5 | Principal component analysis of concatenated embeddings |
| E6 | Procrustes-aligned average |
| E7 | Regularized GCCA |
| E8 | Nonlinear multi-view alignment |
| E9 | Multi-view JEPA |
| E10 | Shared and encoder-specific representations |

Use comparable linear probes, training labels and splits. Match embedding dimensions where feasible to separate representation quality from classifier capacity.

### Stage 3. Compare positive pairs

| ID | Pair construction |
|---|---|
| V0 | Same recording across encoders |
| V1 | Two augmentations of the same recording |
| V2 | Same source in independently sampled backgrounds |
| V3 | Different calls from the same individual |
| V4 | Different individuals of the same species |
| V5 | Same species from different countries |
| V6 | Same event on independent microphones |

V3 through V6 require suitable metadata or new recordings. For a closer test of the theorem, train separate projection models for each encoder using the same positive-pair relationships without a cross-encoder alignment loss. Measure convergence up to rotation on held-out pairs. Compare with directly trained alignment. Enforcing agreement during training limits what observed agreement can establish about spontaneous convergence.

### Stage 4. Evaluate biological usefulness

| Evaluation sample | Question |
|---|---|
| Grouped Osa active learning annotations | Can the representation support classification on acquired examples? |
| Independent random Osa recordings | Does it improve field performance? |
| Unseen Osa sites | Does it transfer spatially? |
| El Silencio | Does it transfer geographically for shared species? |
| AnuraSet | Does it reduce false positives on verified unfamiliar-species negatives? |
| Artificially degraded recordings | How does performance change as audio degrades? |

Exclude protected recordings from all fitting, including unsupervised alignment. Measure macro and per-species average precision, recall at a fixed false-positive rate, false positives per hour, performance across signal-to-noise levels, calibration, rare-species performance, compute cost and annotation efficiency.

## 13. Active learning and retrieval

Similarity search can retrieve the reference species, similar insects, the same location or similar rain. Compare candidate retrieval with independently assessed results to avoid bias toward previously selected Perch candidates.

| Representation | Precision@20 | Precision@100 | New positive recordings |
|---|---:|---:|---:|
| Perch | — | — | — |
| BirdNET | — | — | — |
| AVES | — | — | — |
| GCCA | — | — | — |
| JEPA | — | — | — |

Also compare ordinary uncertainty sampling with **query by committee**, selecting examples where separately trained detectors disagree. Illustrative species probabilities follow.

| Window | Perch | BirdNET | AVES | Interpretation |
|---|---:|---:|---:|---|
| A | 0.98 | 0.96 | 0.95 | Positive agreement |
| B | 0.95 | 0.03 | 0.11 | Strong disagreement |
| C | 0.49 | 0.51 | 0.47 | Shared uncertainty |
| D | 0.02 | 0.04 | 0.01 | Negative agreement |

Investigate whether cases like B uncover unusual calls or environmental shortcuts missed by single-model acquisition. Compare discovery rates and downstream improvement at equal annotation effort.

## 14. Compute and deployment

Assuming three 1,024-dimensional float32 vectors per five-second window, approximate storage in decimal units is as follows.

| Windows | Audio duration | Three encoders |
|---:|---:|---:|
| 10,000 | 13.9 hours | 123 MB |
| 100,000 | 139 hours | 1.23 GB |
| 500,000 | 694 hours | 6.14 GB |
| 1,000,000 | 1,389 hours | 12.29 GB |

Actual storage depends on checkpoint dimensions and temporal pooling. Embedding extraction is a moderate to high one-time cost per configuration. Procrustes and linear probes are relatively inexpensive. Linear CKA and regularized GCCA are low to moderate cost. MLP projectors and JEPAs on cached features are moderate cost. End-to-end JEPA training is the most demanding option.

For deployment, test whether a single encoder and projector can approximate a shared representation learned from all three models. Distill the combined representation into a Perch-based student and compare accuracy, latency and resource use with the full system. Information missing from the student encoder may limit transfer.

## 15. Potential papers

1. **Investigating the Platonic Representation Hypothesis in Bioacoustic Foundation Models.** Measure shared geometry across species, taxonomic groups, environments and recording conditions.
2. **Multi-View Representation Learning for Robust and Data-Efficient Anuran Classification.** Test classification, geographic robustness and annotation efficiency with frozen embeddings.
3. **Good Views of Nature: Learning Recording-Invariant Representations of Animal Vocalizations with Joint-Embedding Predictive Architectures.** Compare synthetic observations, synchronized microphones, geography and biological definitions of equivalence.
4. **Multi-Encoder Agreement and Disagreement for Sample-Efficient Bioacoustic Active Learning.** Study shared representations for retrieval and encoder disagreement for acquisition.

These directions require a broader literature review before claiming novelty. The most valuable new field data for testing the good-view hypothesis directly would be synchronized recordings of the same vocalizations from independent microphones.
