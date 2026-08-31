<p align="center">
  <img src="assets/banner.png" alt="Chest X-Ray Classification banner" width="100%">
</p>

# Chest X-Ray Classification Using Deep Learning

[![CI](https://github.com/rajyadawad/chest-xray-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/rajyadawad/chest-xray-classification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Reproducible](https://img.shields.io/badge/Reproducible-seed%3D42-blueviolet)

End-to-end computer-vision case study classifying chest radiographs into **COVID-19**, **Pneumonia** and **Normal**. Four model families — pixel-vector MLP, classical ensembles, a custom CNN and **MobileNetV2 transfer learning** — are benchmarked under identical pre-processing, fixed seeds and a clinically motivated evaluation protocol, followed by an unsupervised study of the learned representations and **Grad-CAM explainability**.

## Key Achievements

- 🏆 **95.9% test accuracy** with **100% COVID-19 recall** (zero missed COVID-19 cases, n = 116) via two-phase MobileNetV2 fine-tuning
- 🩺 **Clinically framed evaluation** — COVID-19 sensitivity treated as the primary metric; per-class NPV and Expected Calibration Error (< 0.03 per class) reported, not just accuracy
- 🔍 **Explainable AI** — Grad-CAM saliency maps verify the network attends to lung fields rather than annotations or borders
- 📊 **Six-model benchmark** spanning classical ML → deep learning, with stratified 5-fold CV and leakage-safe pipelines (PCA fitted inside each fold)
- 🧩 **Unsupervised validation of learned features** — GMM clustering of CNN embeddings recovers the three diagnostic classes at 94.4% Hungarian-aligned accuracy (ARI 0.82) with zero labels
- ♻️ **Fully reproducible & tested** — global seeding, pinned dependencies, configurable data paths, CLI training/evaluation scripts, pytest smoke tests on CI
- 📐 **Quantified uncertainty** — bootstrap and exact Clopper–Pearson confidence intervals on every headline metric

<p align="center">
  <img src="assets/model_comparison.png" alt="Model comparison" width="92%">
</p>

## Table of Contents

[Overview](#overview) · [Dataset](#dataset) · [Methodology](#methodology) · [Results](#results) · [Statistical Confidence Intervals](#statistical-confidence-intervals) · [Explainable AI](#explainable-ai-xai) · [Repository Structure](#repository-structure) · [Documentation](#documentation) · [Installation](#installation) · [Usage](#usage) · [Testing](#testing) · [Skills Demonstrated](#skills-demonstrated) · [Limitations](#limitations) · [Future Improvements](#future-improvements) · [Author](#author)

## Overview

**Problem.** Rapid, automated triage of chest radiographs. Distinguishing COVID-19 from other pneumonia and healthy lungs supports clinical decision-making when radiologist time and RT-PCR capacity are limited.

**Why it matters medically.** A missed COVID-19 case (false negative) carries far higher risk than a false alarm — an undetected patient can deteriorate untreated and infect others. The whole project is therefore optimised and reported around **COVID-19 sensitivity (recall)**, with class weighting and stratification compensating for the 7.4 : 1 class imbalance.

**Approach.** A deliberate difficulty ladder: start with the simplest neural baseline (MLP on raw pixels), establish strong classical baselines (Random Forest, Gradient Boosting, soft voting), then exploit spatial structure (custom CNN) and pretrained representations (MobileNetV2). Finally, unsupervised clustering and Grad-CAM interrogate *what* the networks learned.

## Dataset

| Class | Train | Test | Total | Share |
|---|---|---|---|---|
| COVID-19 | 460 | 116 | 576 | 9.0% |
| Normal | 1,266 | 317 | 1,583 | 24.6% |
| Pneumonia | 3,418 | 855 | 4,273 | 66.4% |
| **Total** | **5,144** | **1,288** | **6,432** | |

Source: [Chest X-ray (COVID-19 & Pneumonia) on Kaggle](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia). The ~2.2 GB of images are **not** stored in this repository — see [`docs/dataset.md`](docs/dataset.md) for one-command download instructions.

<p align="center">
  <img src="assets/sample_xrays.png" alt="Sample X-rays per class" width="520">
</p>

## Methodology

<p align="center">
  <img src="assets/architecture.png" alt="Model architectures" width="95%">
</p>

| Stage | Detail |
|---|---|
| Pre-processing | Grayscale → 150×150 (INTER_AREA) → [0, 1]; identical for every model |
| Splits | Pre-defined test set untouched; stratified 80/20 train/validation split (`seed = 42`) |
| Imbalance | Inverse-frequency class weights; COVID-19 weight boosted 1.5× for the CNNs |
| EDA | Class distribution, per-class pixel-intensity statistics, Laplacian-variance image-quality audit, PCA separability study |
| Classical models | GridSearchCV tuning; PCA(100) → HistGradientBoosting *inside* the CV pipeline (leakage-safe); soft-voting meta-ensemble |
| Custom CNN | 4 VGG-style blocks (32→256 filters), in-model augmentation (rotation/zoom/contrast), BatchNorm, GAP head, progressive dropout |
| Transfer learning | MobileNetV2 (ImageNet): Phase 1 head-only @ LR 1e-3, Phase 2 top-30 layers @ LR 1e-5; EarlyStopping + ReduceLROnPlateau |
| Unsupervised | K-Means / GMM / Agglomerative on PCA-reduced CNN embeddings; UMAP + HDBSCAN on MobileNetV2 embeddings; ARI / NMI / silhouette / Hungarian-aligned accuracy |

## Results

### Supervised models (held-out test set, n = 1,288)

| Model | Accuracy | Precision (W) | Recall (W) | F1 (W) | COVID-19 Recall |
|---|---|---|---|---|---|
| MLP (baseline) | 83.93% | 0.8595 | 0.8393 | 0.8440 | 0.9483 |
| Random Forest (tuned) | 91.46% | 0.9152 | 0.9146 | 0.9131 | — |
| Gradient Boosting | 94.25% | 0.9425 | 0.9425 | 0.9421 | — |
| Soft Voting Ensemble | 94.25% | 0.9426 | 0.9425 | 0.9419 | 0.8621 |
| Custom CNN | 93.63% | 0.9359 | 0.9363 | 0.9357 | 0.9483 |
| **MobileNetV2 (transfer)** | **95.89%** | **0.9610** | **0.9589** | **0.9594** | **1.0000** |

**MobileNetV2 per-class:** COVID-19 P 1.00 / R 1.00 · Normal P 0.88 / R 0.96 · Pneumonia P 0.98 / R 0.95. Expected Calibration Error < 0.03 for every class — the predicted probabilities can be thresholded meaningfully.

> **On run-to-run variance.** The figures above are the notebook run, which is
> the documented experiment. A later CLI rerun of the same architecture and
> hyperparameters scored 94.88% accuracy with 0.9914 COVID-19 recall — that
> artefact is kept in [`results/metrics/mobilenet_report.txt`](results/metrics/mobilenet_report.txt)
> rather than overwritten, because the spread is a real property of the method.
> Read MobileNetV2 as roughly **95% ± 1pp accuracy** with COVID-19 recall at or
> near 100%, not as a single exact number. The explanation is in
> [`docs/reproducibility.md`](docs/reproducibility.md#why-the-cli-rerun-differs-from-the-notebook).

<p align="center">
  <img src="assets/confusion_matrix.png" alt="MobileNetV2 confusion matrix" width="440">
  <img src="assets/sample_predictions.png" alt="Sample predictions" width="440">
</p>

### Unsupervised clustering (CNN embeddings, Hungarian-aligned)

| Method | Accuracy | ARI | NMI |
|---|---|---|---|
| K-Means | 84.0% | 0.524 | 0.572 |
| **GMM (tied covariance)** | **94.4%** | **0.816** | **0.727** |
| Agglomerative (Ward) | 72.2% | 0.294 | 0.470 |

<p align="center">
  <img src="assets/umap_clusters.png" alt="UMAP clusters" width="560">
</p>

Full figures in [`results/figures/`](results/figures); machine-readable metrics in [`results/metrics/model_comparison.csv`](results/metrics/model_comparison.csv).

## Statistical Confidence Intervals

A point estimate alone can be misleading: the test set contains just **116 COVID-19 images**, so "100% recall" is compatible with a range of true sensitivities. To quantify that uncertainty, [`src/bootstrap_ci.py`](src/bootstrap_ci.py) computes non-parametric **bootstrap** intervals (10,000 resamples, percentile method) for the headline metrics, plus an **exact Clopper–Pearson binomial interval** for COVID-19 recall — necessary because the bootstrap degenerates when zero errors are observed (every resample of all-correct predictions is also all-correct).

| Metric | Mean | 95% Lower | 95% Upper |
|---|---|---|---|
| Accuracy (bootstrap) | 0.9589 | 0.9480 | 0.9697 |
| Macro F1 (bootstrap) | 0.9628 | 0.9526 | 0.9723 |
| COVID-19 Recall (bootstrap) | 1.0000 | 1.0000 | 1.0000 |
| COVID-19 Recall (Clopper–Pearson exact, 116/116) | 1.0000 | **0.9687** | 1.0000 |

**Clinical interpretation.** Observing 116/116 correct COVID-19 detections is strong evidence of high sensitivity, but the exact interval says the data are only sufficient to claim the true recall exceeds **96.9%** with 95% confidence — i.e. up to ~3 in 100 COVID-19 cases could still be missed in deployment. This is precisely why the limitations section calls for external validation on a larger cohort before any clinical claim. Reproduce with:

```bash
python src/bootstrap_ci.py        # writes results/metrics/confidence_intervals.csv
```

## Explainable AI (XAI)

In healthcare, *what* a model predicts matters less than *why*: a classifier that keys on hospital-specific text annotations, electrode wires or image borders will collapse the moment it sees data from another hospital — and no clinician should trust a black box with a differential diagnosis. **Grad-CAM** (gradient-weighted class activation mapping) makes the model auditable by highlighting the pixels that drove each decision.

<p align="center">
  <img src="assets/gradcam_examples.png" alt="Grad-CAM examples" width="92%">
</p>

The implementation ([`src/gradcam.py`](src/gradcam.py)) finds the last convolutional layer automatically, computes class-score gradients with `tf.GradientTape`, and renders original / heatmap / overlay panels for test images of every class:

```bash
python src/train.py --model mobilenet      # train & save the checkpoint
python src/gradcam.py --per-class 2        # generate the saliency figure
```

## Repository Structure

```
chest-xray-classification/
├── README.md
├── CONTRIBUTING.md             # dev setup, conventions, how to run the checks
├── SECURITY.md                 # responsible use, model-file safety, reporting
├── CITATION.cff                # machine-readable citation metadata
├── LICENSE
├── requirements.txt            # runtime dependencies (pinned)
├── requirements-dev.txt        # test/CI dependencies only
├── pytest.ini                  # test discovery config
├── .gitignore
├── .github/
│   ├── workflows/ci.yml        # CI: syntax check, notebook validation, pytest
│   ├── ISSUE_TEMPLATE/         # bug + reproducibility report forms
│   └── PULL_REQUEST_TEMPLATE.md
├── notebooks/
│   └── AAI_N1428966.ipynb      # full experimental case study (Tasks A-D + conclusions)
├── src/
│   ├── data_preprocessing.py   # dataset loading, stratified splits, class weights
│   ├── train.py                # CLI training: MLP / CNN / MobileNetV2 (two-phase)
│   ├── evaluate.py             # test metrics, confusion matrix, prediction grids
│   ├── gradcam.py              # Grad-CAM explainability
│   ├── bootstrap_ci.py         # bootstrap + exact binomial confidence intervals
│   └── utils.py                # seeding, paths, plotting helpers
├── tests/                      # dataset-free smoke tests (pytest)
├── models/                     # saved .keras checkpoints (gitignored)
├── results/
│   ├── figures/                # exported plots
│   └── metrics/                # metric tables, reports, confidence intervals
├── assets/                     # README images
└── docs/
    ├── architecture.md         # module responsibilities & end-to-end data flow
    ├── methodology.md          # experimental design and why each choice was made
    ├── reproducibility.md      # what is seeded, how to regenerate each artefact
    └── dataset.md              # dataset download instructions
```

## Documentation

| Document | What it covers |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Module responsibilities, the two execution paths (notebook vs CLI), end-to-end data flow, testing design |
| [`docs/methodology.md`](docs/methodology.md) | Why each model was chosen, exact hyperparameters, leakage-safe CV, the evaluation protocol |
| [`docs/reproducibility.md`](docs/reproducibility.md) | What is seeded, how to regenerate every artefact, and the honest limits of determinism |
| [`docs/dataset.md`](docs/dataset.md) | Downloading the ~2.2 GB dataset and configuring its path |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development setup, conventions, running the checks |
| [`SECURITY.md`](SECURITY.md) | Responsible-use boundaries, model-file safety, vulnerability reporting |

## Installation

```bash
git clone https://github.com/rajyadawad/chest-xray-classification.git
cd chest-xray-classification

python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Then download the dataset (~2.2 GB) following [`docs/dataset.md`](docs/dataset.md).

## Usage

**Notebook** — the full case study, runs end-to-end (Kernel → Restart & Run All):

```bash
jupyter notebook notebooks/AAI_N1428966.ipynb
```

**Command line:**

```bash
python src/train.py --model mobilenet --epochs 20     # best model
python src/evaluate.py --model mobilenet --save-samples 12
python src/gradcam.py                                 # explainability figure
# other models: --model mlp | cnn
```

To match the notebook exactly, train the custom CNN with `--epochs 50` (the
CLI default of 20 is lower than the 50-epoch ceiling used in the case study);
the MLP and MobileNetV2 defaults already match.

Data directory defaults to `archive/Data/`; override with `--data-dir` or the `XRAY_DATA_DIR` environment variable. All runs are seeded (`seed = 42`).

## Testing

Lightweight smoke tests run on every push via [GitHub Actions](.github/workflows/ci.yml) — no dataset required:

```bash
pip install -r requirements-dev.txt
pytest -v
```

They verify that all modules import, every CLI parses its arguments, plotting
helpers produce valid figures, seeding is deterministic, and the
class-ordering contract that once caused a label-swap bug can never regress.

## Skills Demonstrated

| Area | Specifics |
|---|---|
| Deep Learning | TensorFlow 2 / Keras 3, custom CNN design, BatchNorm, dropout scheduling, in-model augmentation, EarlyStopping / LR scheduling |
| Transfer Learning | Two-phase MobileNetV2 fine-tuning, layer freezing strategies, domain adaptation from ImageNet to radiographs |
| Explainable AI | Grad-CAM with `tf.GradientTape`, saliency-based model auditing for medical imaging |
| Classical ML & Ensembles | Random Forest, HistGradientBoosting, soft voting, GridSearchCV, stratified k-fold CV, leakage-safe pipelines |
| Unsupervised Learning | K-Means, GMM covariance selection, Agglomerative clustering, UMAP, HDBSCAN, Hungarian alignment, ARI/NMI/silhouette |
| Model Evaluation | Per-class precision/recall/F1, NPV, confusion matrices, probability calibration (ECE), bootstrap & Clopper–Pearson confidence intervals, majority-baseline framing |
| Computer Vision | OpenCV pre-processing, interpolation choice, image-quality auditing (Laplacian variance), PCA on images |
| Data Visualisation | Matplotlib/Seaborn publication-quality figures, training diagnostics, embedding projections |
| Software Engineering | Modular `src/` package, type-hinted CLIs (argparse), reproducible seeding, pinned dependencies, clean git hygiene |

## Limitations

- **Single-source data.** One public Kaggle dataset; robustness to different scanners, hospitals and demographics is untested (domain shift is the dominant failure mode for medical imaging models).
- **Small COVID-19 test cohort.** 116 images — the observed 100% recall has a wide confidence interval and should not be over-interpreted.
- **No clinical ground truth beyond labels.** Grad-CAM provides qualitative plausibility checks, not radiologist-validated localisation.
- **2D image-level analysis only.** No patient-level metadata, lateral views or temporal follow-up.

## Future Improvements

- External validation on an independent dataset (e.g. NIH ChestX-ray14, CheXpert) to quantify domain shift
- k-fold ensembling of fine-tuned backbones (EfficientNet, DenseNet-121/CheXNet) with test-time augmentation
- Streamlit / FastAPI demo with drag-and-drop upload, deployed on Hugging Face Spaces
- MLOps: MLflow experiment tracking and DVC data versioning (CI smoke tests already run on every push)
- Statistical rigour: McNemar tests between models (bootstrap/Clopper–Pearson intervals already implemented)

## Author

**Raj Yadawad** — MSc Artificial Intelligence
GitHub: [@rajyadawad](https://github.com/rajyadawad)

## Medical Disclaimer

This project was developed for research and educational purposes as part of an MSc Applied Artificial Intelligence module. It is **not a medical device**, has not undergone clinical validation or regulatory review, and must not be used to inform the diagnosis or treatment of any patient.

## License

Released under the [MIT License](LICENSE). The dataset is distributed under its own Kaggle licence terms.
