# Architecture

How the repository is organised, what each module is responsible for, and how
data flows from raw radiographs to metrics, figures and saliency maps.

Everything described here is derived from the code in [`src/`](../src) and the
case-study notebook [`notebooks/AAI_N1428966.ipynb`](../notebooks/AAI_N1428966.ipynb).

## Two execution paths

The project is reachable in two ways, and it is worth being clear about which
one produced which artefact.

| Path | Entry point | Scope | Produced |
|---|---|---|---|
| **Case study** | `notebooks/AAI_N1428966.ipynb` | All four tasks: EDA, MLP, classical ensembles, CNN, MobileNetV2, unsupervised clustering, calibration | Every metric quoted in the README, `results/metrics/model_comparison.csv`, most figures in `results/figures/` |
| **CLI** | `src/train.py` -> `src/evaluate.py` -> `src/gradcam.py` -> `src/bootstrap_ci.py` | The three neural models (MLP / CNN / MobileNetV2) plus evaluation, explainability and confidence intervals | `models/<name>.keras`, `results/metrics/<model>_report.txt`, per-model figures |

The notebook is the record of the experiment. The `src/` package is a reusable,
testable extraction of the neural-network portion of that experiment — it is not
a re-implementation with different settings. The classical ensemble models
(Random Forest, Gradient Boosting, soft voting) and the Task D clustering study
exist only in the notebook and are not part of the CLI.

> Because the two paths are separate training runs, their MobileNetV2 numbers
> differ slightly. See [reproducibility.md](reproducibility.md#why-the-cli-rerun-differs-from-the-notebook)
> for the exact figures and the explanation.

## Module responsibilities

```
src/
├── utils.py                 # foundation: seeding, canonical paths, plotting helpers
├── data_preprocessing.py    # raw images  -> arrays, splits, class weights
├── train.py                 # arrays      -> trained Keras model + training curves
├── evaluate.py              # model       -> metrics, confusion matrix, prediction grid
├── gradcam.py               # model       -> saliency heatmaps
└── bootstrap_ci.py          # predictions -> confidence intervals
```

Dependencies point in one direction only — `utils` is imported by everything and
imports nothing from the project; `evaluate` and `gradcam` import from `train`
and `data_preprocessing`. There are no circular imports.

### `utils.py`

The single source of truth for three things that are easy to get wrong when
duplicated:

- **`SEED = 42`** and `seed_everything()`, which fixes `PYTHONHASHSEED`, the
  `random` module, NumPy and TensorFlow in one call.
- **`CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"]`** — alphabetical, matching
  `LabelEncoder`'s sort order. This ordering is a contract, not a preference:
  a differently ordered list silently transposes rows of every classification
  report. `tests/test_imports.py::test_constants_consistent` pins it.
- **Path constants** resolved relative to the repository root
  (`REPO_ROOT`, `MODELS_DIR`, `FIGURES_DIR`, `METRICS_DIR`, `DEFAULT_DATA_DIR`),
  so scripts behave identically regardless of the working directory they are
  invoked from.

Matplotlib is switched to the `Agg` backend at import time, which is what makes
the CLI and the CI runner work headlessly.

### `data_preprocessing.py`

```
archive/Data/{train,test}/{COVID19,NORMAL,PNEUMONIA}/*.jpg
    │
    ├─ cv2.imread(..., IMREAD_GRAYSCALE)
    ├─ cv2.resize -> 150x150, interpolation=INTER_AREA
    ├─ float32 / 255.0                     -> [0, 1]
    ├─ np.expand_dims(axis=-1)             -> (N, 150, 150, 1)
    ├─ shuffle(random_state=SEED)
    │
    ├─ train_test_split(test_size=0.20, stratify=y, random_state=SEED)
    └─ compute_class_weight("balanced")    -> inverse-frequency weights
```

`load_split()` handles one directory; `load_dataset()` composes the two splits
and carves the stratified validation set. The pre-defined Kaggle test set is
loaded separately and never enters the train/validation split, so there is no
leakage across the evaluation boundary.

`INTER_AREA` is the appropriate choice here because every operation is a
downscale — it area-averages rather than point-samples, which preserves the
diffuse opacities that distinguish the classes.

### `train.py`

Three model builders behind one `--model` flag, dispatched through the
`TRAINERS` dict:

| Builder | Input | Shape of the model |
|---|---|---|
| `build_mlp` | flattened 150x150 vector (22,500) | Dense 15 -> 25 -> 25 -> 20 -> 3, Adam defaults |
| `build_cnn` | 96x96x1 | 4 VGG-style blocks (32, 64, 128, 256 filters), in-model `RandomRotation`/`RandomZoom`/`RandomContrast`, BatchNorm before ReLU, progressive dropout 0.10 -> 0.20, GAP -> Dense 256 -> 3, Adam @ 2e-4 |
| `train_mobilenet` | 224x224x3 in [-1, 1] | ImageNet MobileNetV2 base + GAP -> Dropout 0.4 -> Dense 128 -> Dropout 0.3 -> Dense 3 |

Two details worth calling out:

- **Augmentation lives inside the model**, as Keras preprocessing layers. They
  are active during `fit()` and inert at inference, so evaluation and Grad-CAM
  see untransformed images without any extra bookkeeping.
- **COVID-19 weighting is applied twice.** `compute_class_weight("balanced")`
  handles the 7.4 : 1 imbalance; the CNN and MobileNetV2 trainers then multiply
  class 0 by a further `1.5`. This is the training-side expression of the
  project's clinical premise that a false negative costs more than a false alarm.

`preprocess_for_mobilenet()` bridges the grayscale pipeline to an ImageNet
backbone: `grayscale_to_rgb` -> resize to 224 -> rescale to [0, 255] -> the
official `mobilenet_v2.preprocess_input` (which maps to [-1, 1]). Keeping this
in `train.py` and importing it from `evaluate.py` and `gradcam.py` guarantees
train/inference preprocessing cannot drift apart.

**Two-phase fine-tuning** is the core of the best model:

```
Phase 1   base.trainable = False      Adam 1e-3    <=10 epochs   EarlyStopping(val_accuracy, patience=3)
          └─ train only the new head, so random head gradients cannot
             destroy the pretrained ImageNet filters

Phase 2   base.trainable = True       Adam 1e-5    N epochs      EarlyStopping(val_accuracy, patience=5)
          for layer in base.layers[:-30]: layer.trainable = False
          └─ adapt only the top 30 layers (the most task-specific ones)
             at a 100x smaller learning rate        + ReduceLROnPlateau(0.5, patience=3)
```

### `evaluate.py`

Loads `models/<model>.keras`, routes the test set through `prepare_inputs()`
(the per-model input transform), and writes:

- `results/metrics/<model>_report.txt` — accuracy, COVID-19 recall, macro F1,
  the full per-class `classification_report` and the confusion matrix
- `results/figures/<model>_confusion_matrix.png`
- with `--save-samples N`, a labelled prediction grid, colour-coded by
  correctness, sampled evenly across classes with a seeded RNG

### `gradcam.py`

`find_last_conv_layer()` walks the model in reverse and returns the first layer
with a 4-D output, so the script works on any of the architectures without a
hard-coded layer name. `compute_gradcam()` uses `tf.GradientTape` to get the
gradient of the class score with respect to that layer's activations, averages
them into per-channel weights, and produces a ReLU'd, normalised heatmap that
is upsampled and alpha-blended over the original radiograph.

### `bootstrap_ci.py`

The only module that can run with **no dataset and no model**: with
`--confusion-matrix`, `pairs_from_confusion_matrix()` reconstructs the
`(y_true, y_pred)` multiset, which is sufficient for every metric involved.
This is what makes the statistics reproducible from this repository alone, and
it is what `tests/test_cli.py::test_bootstrap_ci_from_confusion_matrix`
exercises end to end.

It reports both a percentile bootstrap and an exact Clopper–Pearson interval,
because the bootstrap degenerates on a perfect subgroup score — every resample
of 116 correct predictions is also all-correct, giving a misleading `[1.0, 1.0]`.

## End-to-end data flow

```
                    archive/Data/            (gitignored, ~2.2 GB, see dataset.md)
                          │
                          ▼
              data_preprocessing.load_dataset()
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
       X_train          X_val          X_test          + class_weights
          │               │               │
          └───────┬───────┘               │
                  ▼                       │
             train.py  --model {mlp,cnn,mobilenet}
                  │                       │
                  ├──> models/<model>.keras
                  └──> results/figures/<model>_training_curves.png
                                          │
                  ┌───────────────────────┤
                  ▼                       ▼
            evaluate.py                gradcam.py
                  │                       │
                  │                       └──> results/figures/gradcam_examples.png
                  ├──> results/metrics/<model>_report.txt
                  ├──> results/figures/<model>_confusion_matrix.png
                  └──> results/figures/sample_predictions.png
                  │
                  ▼
           bootstrap_ci.py
                  └──> results/metrics/confidence_intervals.csv
```

## Where outputs land

| Directory | Contents | Tracked in git? |
|---|---|---|
| `archive/` | The Kaggle dataset | No — gitignored |
| `models/` | `.keras` checkpoints | No — gitignored except `.gitkeep` |
| `results/figures/` | Every generated plot | Yes |
| `results/metrics/` | Metric tables, reports, confidence intervals | Yes |
| `assets/` | The subset of figures the README embeds | Yes |

`assets/` is a presentation copy, not a second source of truth: `evaluate.py`
and `gradcam.py` `shutil.copy()` their headline figures there so the README has
stable image paths that do not change when `results/figures/` is regenerated.

## Testing architecture

The suite in [`tests/`](../tests) is designed around one constraint: **CI has no
dataset and no GPU**. It therefore tests the parts that can be verified without
them, which is more than it sounds:

- `test_imports.py` — every module imports cleanly (this alone exercises the
  whole TensorFlow/OpenCV/scikit-learn import chain), plus the class-ordering
  contract described above.
- `test_cli.py` — each of the five entry points is launched in a **subprocess**
  and must parse its arguments and exit 0 on `--help`; `train.py` must reject an
  unknown `--model` with argparse's exit code 2; and `bootstrap_ci.py` runs a
  full statistical computation from a small confusion matrix.
- `test_utils.py` — seeding is genuinely reproducible, and both plotting
  helpers write non-trivial PNGs.

`tests/conftest.py` puts `src/` on `sys.path`, which is why the modules import
as top-level names in tests exactly as they do when run as scripts.
