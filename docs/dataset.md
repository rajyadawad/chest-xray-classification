# Dataset: Chest X-ray (COVID-19 & Pneumonia)

The dataset is **not** included in this repository (≈ 2.2 GB, 6,432 images),
which is far beyond GitHub's recommended repository size. Download it once and
place it locally as described below.

## Source

- **Kaggle:** [prashant268/chest-xray-covid19-pneumonia](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia)
- 3 classes: `COVID19`, `NORMAL`, `PNEUMONIA`
- Pre-defined train/test split

| Class | Train | Test | Total |
|---|---|---|---|
| COVID19 | 460 | 116 | 576 |
| NORMAL | 1,266 | 317 | 1,583 |
| PNEUMONIA | 3,418 | 855 | 4,273 |
| **Total** | **5,144** | **1,288** | **6,432** |

## Download

### Option 1 — Kaggle CLI (recommended)

```bash
pip install kaggle
# place your kaggle.json API token in ~/.kaggle/ (see kaggle.com/settings)
kaggle datasets download -d prashant268/chest-xray-covid19-pneumonia -p archive --unzip
```

### Option 2 — Manual

1. Open the [dataset page](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia) and click **Download**.
2. Extract the ZIP into the repository's `archive/` folder.

## Expected layout

```
chest-xray-classification/
└── archive/
    └── Data/
        ├── train/
        │   ├── COVID19/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── COVID19/
            ├── NORMAL/
            └── PNEUMONIA/
```

## Using a different location

If the data lives elsewhere, either:

- set the environment variable before running:
  `set XRAY_DATA_DIR=D:\data\chest-xray\Data` (Windows) /
  `export XRAY_DATA_DIR=/data/chest-xray/Data` (macOS/Linux), or
- pass `--data-dir <path>` to `src/train.py` / `src/evaluate.py`.

`archive/` is listed in `.gitignore`, so the images can never be committed by
accident.
