# Reproducibility

What is controlled, what is not, and exactly how to regenerate each published
artefact.

## Environment the published results came from

| | |
|---|---|
| Python | 3.12 (the notebook was last executed under 3.13.5; both work) |
| OS | Windows 11 |
| Compute | **CPU only.** The notebook output records TensorFlow's warning that GPU support is unavailable on native Windows for TensorFlow >= 2.11 |
| Dependencies | Exactly the pins in [`requirements.txt`](../requirements.txt) |
| Seed | `42` everywhere |

The CPU-only detail is worth knowing: it removes cuDNN's non-deterministic
kernel selection as a source of run-to-run variance, but it does not make
training fully deterministic (see [Limits of determinism](#limits-of-determinism)).

## Setup

```bash
git clone https://github.com/rajyadawad/chest-xray-classification.git
cd chest-xray-classification

python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt   # only needed to run the tests
```

Then obtain the dataset (~2.2 GB, not in the repository) following
[`dataset.md`](dataset.md). Verify the layout before training:

```bash
python src/data_preprocessing.py --data-dir archive/Data
```

This prints the per-class image counts and the resulting split shapes. They
should match:

```
Train (4115, 150, 150, 1) | Val (1029, 150, 150, 1) | Test (1288, 150, 150, 1)
```

If the counts differ, the dataset is incomplete — nothing downstream will
reproduce.

## What is seeded

`seed_everything()` in [`src/utils.py`](../src/utils.py) is called at the start
of every CLI entry point and sets:

| Source of randomness | Control |
|---|---|
| Python hashing | `os.environ["PYTHONHASHSEED"] = "42"` |
| Python `random` | `random.seed(42)` |
| NumPy legacy global RNG | `np.random.seed(42)` |
| TensorFlow / Keras | `tf.random.set_seed(42)` |

In addition, `random_state=42` is passed explicitly to every scikit-learn
component that accepts it — `train_test_split`, `shuffle`, `StratifiedKFold`,
`PCA`, `RandomForestClassifier`, `HistGradientBoostingClassifier`,
`GridSearchCV` — and `evaluate.plot_sample_predictions()` uses its own seeded
`np.random.default_rng(42)` so the sample grid is stable across runs.

Deterministic by construction, independent of seeding:

- **Which images land in which split.** `train_test_split(..., stratify=y,
  random_state=42)` on a fixed file listing gives the same partition every time.
- **Class ordering.** `CLASSES` is alphabetical and matches `LabelEncoder`'s
  sort order; `tests/test_imports.py::test_constants_consistent` fails if this
  is ever changed.
- **Grad-CAM sample selection.** The first N test images of each class, not a
  random draw.

## Reproducing each artefact

### Confidence intervals — no dataset or model required

This is the one headline result that is fully reproducible from a clean clone,
because the statistics depend only on the confusion matrix:

```bash
python src/bootstrap_ci.py --confusion-matrix "116,0,0,0,304,13,0,40,815"
```

Writes [`results/metrics/confidence_intervals.csv`](../results/metrics/confidence_intervals.csv).
The matrix is row-major in `COVID19, NORMAL, PNEUMONIA` order and is the
MobileNetV2 test-set confusion matrix from the notebook.

### The full case study

```bash
jupyter notebook notebooks/AAI_N1428966.ipynb
# Kernel -> Restart & Run All
```

This regenerates every number in the README, including the Task B classical
ensembles and the Task D clustering study, which exist only in the notebook.

### Individual models via the CLI

```bash
python src/train.py --model mlp       --epochs 20    # matches the notebook
python src/train.py --model cnn       --epochs 50    # matches the notebook
python src/train.py --model mobilenet --epochs 20    # matches the notebook

python src/evaluate.py --model mobilenet --save-samples 12
python src/gradcam.py --per-class 2
```

> **Note the `--epochs 50` for the CNN.** `train.py` defaults to `--epochs 20`,
> but the notebook trained the custom CNN with a 50-epoch ceiling (early
> stopping halted it at epoch 26). Running the CNN with the default 20 will not
> reproduce the notebook's 93.63%. The MLP and MobileNetV2 defaults already
> match the notebook: MLP 20 epochs, MobileNetV2 Phase 1 `min(10, epochs)` = 10
> and Phase 2 = 20.

## Why the CLI rerun differs from the notebook

**This repository contains two different sets of MobileNetV2 numbers, and it is
deliberate that both are kept.**

| Source | Test accuracy | COVID-19 recall | Confusion matrix (COVID row) |
|---|---|---|---|
| Notebook run — quoted in the README | **0.9589** | **1.0000** | `[116, 0, 0]` |
| CLI rerun — [`results/metrics/mobilenet_report.txt`](../results/metrics/mobilenet_report.txt) | 0.9488 | 0.9914 | `[115, 1, 0]` |

These are two independent training runs of the same architecture and the same
hyperparameters, not a discrepancy in the code. The README's headline figures
are the notebook run, which is the documented experiment; the `.txt` report is
the artefact of a later CLI execution and is left in place rather than
overwritten, because deleting it would hide the run-to-run variance that is a
real property of the method.

The practical reading: MobileNetV2 lands around **95% ± 1pp accuracy** with
COVID-19 recall at or very near 100%, and a single run's exact figure should
not be over-interpreted. This is the same point the Clopper–Pearson interval
makes statistically — the data support "true COVID-19 sensitivity above 96.9%",
not "perfect sensitivity".

The corresponding figures are kept separate too:
`results/figures/mobilenetv2_confusion_matrix.png` is the notebook run (the one
the README embeds via `assets/confusion_matrix.png`);
`results/figures/mobilenet_confusion_matrix.png` is the CLI run.

## Limits of determinism

Identical seeds do not guarantee bit-identical neural-network results across
machines. Known sources of variation, in rough order of impact:

1. **Non-deterministic op implementations.** TensorFlow's multi-threaded CPU
   kernels reduce floating-point values in a non-fixed order, and
   floating-point addition is not associative. Setting
   `TF_DETERMINISTIC_OPS=1` and constraining thread counts reduces this at a
   significant speed cost; the published runs did not do so.
2. **Early stopping on a knife edge.** `EarlyStopping` restores the best epoch
   by validation metric. When two epochs are nearly tied, tiny numeric
   differences select a different checkpoint — which is enough to move test
   accuracy by around a percentage point, as seen above.
3. **Library and hardware differences.** Different BLAS backends, CPU
   instruction sets (AVX2 vs AVX-512) and TensorFlow builds produce different
   rounding.
4. **Python version.** The notebook was last run on 3.13.5; `requirements.txt`
   is validated on 3.12.

What *is* reliably reproducible:

- The data splits, class ordering and class weights — exactly.
- All classical Task B models — scikit-learn with a fixed `random_state` on
  fixed data is deterministic.
- Everything computed from a stored confusion matrix, including the confidence
  intervals.
- Qualitative conclusions: the model ranking (MobileNetV2 > Gradient Boosting ≈
  Voting > CNN > Random Forest > MLP), the near-perfect COVID-19 recall of the
  transfer-learned model, and the finding that GMM on CNN embeddings recovers
  the diagnostic classes without labels.

## Verifying the repository itself

No dataset needed — this is what CI runs on every push:

```bash
python -m compileall -q src tests                    # syntax check
python -c "import nbformat; nbformat.validate(nbformat.read('notebooks/AAI_N1428966.ipynb', as_version=4))"
pytest -v                                            # 18 tests
```

The suite covers module imports across the full TensorFlow/OpenCV/scikit-learn
chain, argument parsing for all five entry points, the class-ordering contract,
seeding determinism, plotting helpers, and an end-to-end run of the confidence
interval computation.

## Configuring paths

The dataset location is resolved once, in `utils.DEFAULT_DATA_DIR`:

```python
DEFAULT_DATA_DIR = os.environ.get("XRAY_DATA_DIR", os.path.join(REPO_ROOT, "archive", "Data"))
```

So all three of these work, in increasing order of precedence:

```bash
# 1. default — archive/Data relative to the repository root
python src/train.py --model mobilenet

# 2. environment variable
export XRAY_DATA_DIR=/data/chest-xray/Data     # Windows: set XRAY_DATA_DIR=D:\data\chest-xray\Data
python src/train.py --model mobilenet

# 3. explicit flag
python src/train.py --model mobilenet --data-dir /data/chest-xray/Data
```

All paths in the codebase are derived from `REPO_ROOT`, which is computed from
`__file__`. There are no absolute or machine-specific paths anywhere in the
repository, so scripts can be run from any working directory.
