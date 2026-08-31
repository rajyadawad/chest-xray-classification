# Methodology

The experimental design behind the results in the [README](../README.md): why
each model was chosen, how it was configured, and how it was evaluated.

All configuration values below are taken directly from
[`notebooks/AAI_N1428966.ipynb`](../notebooks/AAI_N1428966.ipynb) and
[`src/`](../src). Nothing here is inferred.

## 1. Framing the problem

The task is three-class classification of chest radiographs into `COVID19`,
`NORMAL` and `PNEUMONIA`. Two properties of the problem drive every decision
that follows:

**The classes are heavily imbalanced.** PNEUMONIA accounts for 66.4% of the
data and COVID-19 for 9.0% — a ratio of roughly 7.4 : 1. A model that predicts
PNEUMONIA unconditionally scores 66.38% accuracy without learning anything.
That majority-class baseline is reported alongside every model in the notebook
precisely so accuracy is never read in isolation.

**The error costs are asymmetric.** A missed COVID-19 case is clinically far
more expensive than a false alarm: the patient goes untreated and remains
infectious, whereas a false positive costs a confirmatory test. **COVID-19
recall (sensitivity) is therefore the primary metric**, and accuracy is
secondary.

This asymmetry is not just a reporting choice — it is built into training:

| Mechanism | Where | Effect |
|---|---|---|
| `compute_class_weight("balanced")` | `data_preprocessing.load_dataset()` | Inverse-frequency weights correct the 7.4 : 1 imbalance |
| `weights[0] *= 1.5` | `train.train_cnn()`, `train.train_mobilenet()` | Penalises COVID-19 errors a further 50% beyond balanced |
| `class_weight='balanced'` | Random Forest estimators (notebook Task B) | Same correction for the classical models |
| Stratified splits everywhere | `train_test_split(stratify=y)`, `StratifiedKFold` | Class proportions preserved in every split and fold |

## 2. Pre-processing

One pipeline, applied identically to every model, so that model comparisons are
not confounded by differences in input handling:

```
read grayscale -> resize 150x150 (INTER_AREA) -> float32/255 -> (N, 150, 150, 1)
```

- **Grayscale.** Radiographs carry no colour information; the three channels of
  a JPEG are redundant and triple the memory cost.
- **150x150.** A compromise between preserving diffuse opacities and keeping the
  full 6,432-image dataset in memory as dense arrays.
- **`INTER_AREA`.** Every resize here is a downscale, and `INTER_AREA`
  area-averages the source pixels rather than point-sampling them, which avoids
  aliasing away the low-contrast texture that separates the classes.
- **`/255.0`.** Scales to [0, 1], which keeps gradients well conditioned.

Per-model input transforms are applied on top of this shared base, and are kept
in one place (`train.preprocess_for_mobilenet`, `evaluate.prepare_inputs`) so
training and inference cannot diverge:

| Model | Transform |
|---|---|
| MLP | flatten to a 22,500-dim vector |
| Custom CNN | resize to 96x96x1 |
| MobileNetV2 | grayscale -> RGB, resize to 224x224, rescale to [0, 255], then `mobilenet_v2.preprocess_input` -> [-1, 1] |

## 3. Data splits

| Split | Size | Source |
|---|---|---|
| Train | 4,115 | 80% of the Kaggle `train/` folder, stratified |
| Validation | 1,029 | 20% of the Kaggle `train/` folder, stratified |
| Test | 1,288 | The pre-defined Kaggle `test/` folder, untouched |

The test set is loaded by a separate call to `load_split()` and never
participates in the train/validation split, model selection, early stopping or
hyperparameter search. It is read exactly once per model, at evaluation time.

## 4. Exploratory analysis

Before modelling, the notebook establishes what the data actually looks like:

- **Class distribution** — quantifies the imbalance and fixes the majority
  baseline at 66.38%.
- **Pixel-intensity distributions**, overall and per class — checks whether the
  classes are separable by brightness alone (they are not, which justifies
  spatial models).
- **Image-quality audit via Laplacian variance** — flags blurred or degenerate
  images, i.e. verifies that low performance would not simply be a data-quality
  artefact.
- **PCA separability study** — projects the raw pixel vectors to 2-D to show
  that the classes overlap substantially in raw pixel space. This is the
  empirical motivation for the whole difficulty ladder that follows.

## 5. The model ladder

The four model families were chosen to isolate one variable at a time, so each
step attributes its improvement to a specific modelling idea.

### Task A — MLP on raw pixels (the baseline)

`Dense(15) -> Dense(25) -> Dense(25) -> Dense(20) -> Dense(3, softmax)`, Adam
defaults, batch size 32, `EarlyStopping(val_loss, patience=5,
restore_best_weights=True)`.

Flattening discards all spatial structure, so this measures how much is
achievable from pixel intensities alone. It is the control for every later
claim about spatial modelling.

### Task B — Classical ensembles

| Model | Configuration |
|---|---|
| Random Forest (baseline) | `n_estimators=100, max_depth=15, class_weight='balanced', random_state=42` |
| Random Forest (tuned) | `GridSearchCV` over `n_estimators ∈ {50, 100, 200}` x `max_depth ∈ {10, 20, 30}`, 9 combinations x 5 folds = 45 fits, scoring accuracy |
| Gradient Boosting | `Pipeline([PCA(n_components=100), HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=4, early_stopping='auto', n_iter_no_change=15)])` |
| Soft Voting | `VotingClassifier([('rf', rf_for_vote), ('gb', gb_for_vote)], voting='soft')` |

Two methodological points matter more than the scores:

**Leakage-safe dimensionality reduction.** PCA is placed *inside* the
`Pipeline`, not fitted once on the full training set beforehand. Under
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, scikit-learn
re-fits the PCA on each training fold only, so no information from a validation
fold reaches the transform. Fitting PCA before cross-validation is a common and
silent source of optimistic bias; doing it correctly costs compute and is the
difference between a trustworthy CV estimate and an inflated one.

**Soft voting over hard voting.** `voting='soft'` averages predicted
probabilities rather than counting votes, which keeps the confidence
information that the asymmetric-cost framing depends on.

### Task C — Custom CNN

Four VGG-style blocks with 32, 64, 128 and 256 filters (the first three
double-convolution, the last single), each `Conv2D(3x3, use_bias=False) ->
BatchNormalization -> ReLU`, then `MaxPooling2D(2x2)` and dropout increasing
0.10 -> 0.15 -> 0.20 -> 0.20. Head: `GlobalAveragePooling2D -> Dense(256) ->
BatchNorm -> ReLU -> Dropout(0.30) -> Dense(3, softmax)`. Adam @ 2e-4, batch
size 64.

Design choices and their reasons:

- **`use_bias=False` before BatchNorm** — BatchNorm's `beta` parameter already
  supplies the shift, so a bias term would be redundant.
- **Global average pooling instead of `Flatten` + large Dense** — removes the
  bulk of the parameters that would otherwise sit in the classifier head, which
  is the main overfitting risk on a dataset this size.
- **Progressive dropout** — deeper layers hold more task-specific, more
  overfittable features, so regularisation increases with depth.
- **In-model augmentation** (`RandomRotation(0.03)`, `RandomZoom(±0.05)`,
  `RandomContrast(0.10)`) — deliberately conservative. Radiographs are captured
  in a standard orientation, so aggressive geometric augmentation would produce
  anatomically implausible images. The contrast jitter is the one that reflects
  genuine variation across imaging equipment.
- **`EarlyStopping(val_accuracy, patience=8)` + `ReduceLROnPlateau(factor=0.5,
  patience=5, min_lr=1e-6)`.**

### Task C (advanced) — MobileNetV2 transfer learning

The best model. ImageNet-pretrained MobileNetV2 base, `include_top=False`, with
head `GlobalAveragePooling2D -> Dropout(0.4) -> Dense(128, relu) -> Dropout(0.3)
-> Dense(3, softmax)`.

**Two-phase fine-tuning:**

| | Phase 1 | Phase 2 |
|---|---|---|
| Base | frozen (`base.trainable = False`) | top 30 layers trainable |
| Learning rate | Adam 1e-3 | Adam 1e-5 |
| Epochs | `min(10, epochs)` | `epochs` |
| Early stopping | `val_accuracy`, patience 3 | `val_accuracy`, patience 5 |
| LR schedule | — | `ReduceLROnPlateau(0.5, patience=3, min_lr=1e-8)` |

The two phases exist to solve one specific problem. At initialisation the head
is random, so its gradients are large and effectively noise. Backpropagating
them into pretrained convolutional filters destroys exactly the features that
make transfer learning worth doing. Phase 1 trains the head to convergence
against a frozen backbone; only then is the backbone unfrozen, and at a
100x smaller learning rate so adaptation is gentle. Restricting Phase 2 to the
top 30 layers preserves the general-purpose early filters (edges, textures) and
adapts only the layers that encode task-specific semantics.

## 6. Evaluation protocol

**Metrics.** Accuracy is reported but never alone. Every model is scored on
weighted precision/recall/F1, macro F1, per-class precision/recall/F1, and
**COVID-19 recall** as the headline clinical metric. The notebook additionally
reports **Negative Predictive Value** per class — P(truly not X | predicted not
X) — which is the quantity that matters when a negative result is used to
discharge a patient.

**Calibration.** For MobileNetV2 the notebook computes **Expected Calibration
Error** per class (COVID19 0.0021, PNEUMONIA 0.0247, NORMAL 0.0262 — all below
0.03). This matters because a model whose probabilities are meaningful can have
its decision threshold tuned to trade specificity for sensitivity; a
miscalibrated model cannot, no matter how good its accuracy.

**Cross-validation.** Classical models are assessed with 5-fold
`StratifiedKFold(shuffle=True, random_state=42)` in addition to the held-out
test set. Neural models use the held-out validation split for early stopping
and the untouched test set for the final figures.

**Uncertainty quantification.** [`src/bootstrap_ci.py`](../src/bootstrap_ci.py)
puts intervals on the headline numbers:

- **Percentile bootstrap**, 10,000 resamples, for accuracy and macro F1.
- **Exact Clopper–Pearson binomial interval** for COVID-19 recall. This is
  necessary rather than decorative: with 116/116 correct, every bootstrap
  resample is also all-correct, so the bootstrap returns a degenerate
  `[1.0, 1.0]` interval that overstates certainty. Clopper–Pearson gives the
  honest answer — a 95% lower bound of **0.9687**, i.e. the data support a claim
  of "true sensitivity above ~96.9%", not "perfect sensitivity".

**Unsupervised validation (Task D).** Rather than treating clustering as a
separate exercise, it is used to interrogate the supervised features: CNN
embeddings are PCA-reduced and clustered with K-Means, Gaussian Mixture Models
(covariance type selected empirically) and Ward agglomerative clustering, then
aligned to the true labels with the **Hungarian algorithm** and scored with
ARI, NMI, silhouette and Calinski–Harabasz. GMM with tied covariance recovers
the three diagnostic classes at 94.4% accuracy (ARI 0.816) using no labels at
all — evidence that the network learned genuinely class-discriminative
structure rather than memorising the training set. A second study projects
MobileNetV2 embeddings with UMAP and clusters them with HDBSCAN, which finds 6
clusters with 3.4% noise, indicating substructure within the diagnostic classes.

**Explainability.** Grad-CAM is applied to test images from every class as a
safety check specific to medical imaging: chest X-ray datasets are known to
contain hospital-specific text annotations, electrode wires and border
artefacts that a network can exploit as shortcuts. Verifying that the saliency
mass falls on lung fields is a qualitative check that the model is not one of
those shortcut learners. It is a plausibility check, not radiologist-validated
localisation — see the README's Limitations section.

## 7. Reproducibility controls

`seed = 42` is applied through `seed_everything()` to `PYTHONHASHSEED`,
`random`, NumPy and TensorFlow, and is passed explicitly as `random_state` to
every scikit-learn estimator, split and search. Dependencies are pinned in
`requirements.txt`. Full detail, including the known limits of GPU determinism,
is in [reproducibility.md](reproducibility.md).
