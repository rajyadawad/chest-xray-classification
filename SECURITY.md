# Security and Responsible Use

## Scope

This repository contains research code for a university case study: training
and evaluation scripts, a Jupyter notebook, generated figures and metric
tables. It is **not** a service, has no network interface, no authentication,
no user data storage and no deployment target.

The realistic risk surface is therefore small, and consists of:

- The pinned third-party dependencies in [`requirements.txt`](requirements.txt)
- Loading `.keras` model files (see below)
- Misuse of the model's outputs (see below)

## Reporting a vulnerability

Open a [GitHub issue](https://github.com/rajyadawad/chest-xray-classification/issues)
for anything non-sensitive — dependency advisories, insecure defaults, unsafe
example code.

For something you believe should not be disclosed publicly, use GitHub's
[private vulnerability reporting](https://github.com/rajyadawad/chest-xray-classification/security/advisories/new)
rather than a public issue.

This is a personal portfolio project maintained on a best-effort basis. There
is no guaranteed response time and no security-patch commitment. Anyone relying
on this code should vendor and review it themselves.

## Model file safety

`src/evaluate.py` and `src/gradcam.py` call `tf.keras.models.load_model()` on
files under `models/`. Keras model files can carry serialised Python objects
(for example Lambda layers), and loading one is equivalent to running code from
its author.

**Only load checkpoints you produced yourself with `src/train.py`, or that come
from a source you trust.** No pretrained checkpoint is distributed in this
repository — `models/` is gitignored apart from `.gitkeep`, so a clean clone has
nothing to load until you train it.

## Data handling

The dataset is **not** redistributed here. It is downloaded directly from
Kaggle by the user under Kaggle's own licence terms — see
[`docs/dataset.md`](docs/dataset.md).

The images are public, de-identified chest radiographs. This repository does not
process personally identifiable information, and no patient identifiers, DICOM
headers or metadata are ingested at any point: `data_preprocessing.load_split()`
reads pixel data only, via `cv2.imread(..., IMREAD_GRAYSCALE)`.

If you adapt this code to your own data, note that clinical images frequently
carry burned-in identifiers in the pixels themselves and identifiers in DICOM
headers. De-identification is your responsibility and is not handled here.

## Credentials

No credentials are required to run anything in this repository.

Downloading the dataset via the Kaggle CLI requires a `kaggle.json` API token.
That file belongs in `~/.kaggle/`, **never** in the repository — it is listed in
[`.gitignore`](.gitignore) along with `.env` and `*.local` as a safeguard. If
you ever commit one, revoke the token in your Kaggle account settings
immediately; removing the file in a later commit does not remove it from the
repository history.

## Responsible use — this is not a medical device

This is the most important item on this page.

The model in this repository is a coursework artefact trained on a single
public Kaggle dataset. It has **not** undergone clinical validation, external
validation on an independent cohort, or any regulatory review (FDA, UKCA, CE,
MHRA or otherwise).

**Do not use it, or any model trained from it, to inform the diagnosis,
triage, or treatment of any patient.**

Specific technical reasons, not just boilerplate:

- **Single-source training data.** Robustness to other scanners, hospitals,
  acquisition protocols and demographics is untested. Domain shift is the
  dominant failure mode for medical imaging models, and a model can lose most
  of its accuracy on data from a different site while appearing perfect on its
  own test set.
- **Small COVID-19 cohort.** The reported 100% COVID-19 recall is measured on
  116 test images. The exact Clopper–Pearson interval places the 95% lower
  bound at 0.9687 — the evidence supports "above roughly 97% sensitivity", not
  "perfect". Up to about 3 in 100 cases could still be missed.
- **Labels are the only ground truth.** There is no radiologist-adjudicated
  reference standard, and Grad-CAM provides qualitative plausibility checks
  rather than validated localisation.
- **Known shortcut-learning risk.** Public chest X-ray datasets are documented
  to contain site-specific text annotations, markers and border artefacts that
  a network can exploit instead of pathology. Grad-CAM is used here to check
  for this, but a qualitative check on a sample of images is not proof of
  absence.

See also the [medical disclaimer](README.md#medical-disclaimer) in the README.
