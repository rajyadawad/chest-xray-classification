"""Bootstrap confidence intervals for the headline test-set metrics.

Point estimates on a 1,288-image test set (only 116 COVID-19 cases) carry
real sampling uncertainty. This script quantifies it with non-parametric
bootstrap resampling (percentile method) for accuracy, macro F1 and COVID-19
recall, plus an exact Clopper-Pearson binomial interval for COVID-19 recall —
the bootstrap degenerates when zero errors are observed (every resample of
all-correct predictions is also all-correct), whereas the exact interval
honestly reflects the limited cohort size.

Usage:
    # from a saved checkpoint (requires the dataset)
    python src/bootstrap_ci.py --model mobilenet

    # from a confusion matrix (no dataset/model needed), row-major,
    # class order COVID19, NORMAL, PNEUMONIA:
    python src/bootstrap_ci.py --confusion-matrix "116,0,0,0,304,13,0,40,815"

Writes results/metrics/confidence_intervals.csv.
"""

import argparse
import csv
import os

import numpy as np
from scipy.stats import beta

from utils import CLASSES, DEFAULT_DATA_DIR, METRICS_DIR, MODELS_DIR, SEED, ensure_dirs

N_CLASSES = len(CLASSES)
COVID_IDX = 0  # COVID19 is first in alphabetical class order


def pairs_from_confusion_matrix(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand a confusion matrix into (y_true, y_pred) sample pairs.

    Bootstrap statistics depend only on the multiset of (true, pred) pairs,
    which the confusion matrix fully determines.
    """
    y_true, y_pred = [], []
    for t in range(N_CLASSES):
        for p in range(N_CLASSES):
            y_true.extend([t] * int(cm[t, p]))
            y_pred.extend([p] * int(cm[t, p]))
    return np.array(y_true), np.array(y_pred)


def metrics_from_pairs(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy, macro F1 and COVID-19 recall computed from a confusion matrix."""
    cm = np.bincount(y_true * N_CLASSES + y_pred, minlength=N_CLASSES**2).reshape(
        N_CLASSES, N_CLASSES
    )
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {
        "accuracy": tp.sum() / cm.sum(),
        "macro_f1": np.nanmean(f1),
        "covid_recall": recall[COVID_IDX],
    }


def bootstrap_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, tuple[float, float, float]]:
    """Percentile-bootstrap (mean, lower, upper) for each metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {"accuracy": [], "macro_f1": [], "covid_recall": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for key, value in metrics_from_pairs(y_true[idx], y_pred[idx]).items():
            if not np.isnan(value):
                samples[key].append(value)
    out = {}
    for key, vals in samples.items():
        arr = np.array(vals)
        out[key] = (
            float(arr.mean()),
            float(np.percentile(arr, 100 * alpha / 2)),
            float(np.percentile(arr, 100 * (1 - alpha / 2))),
        )
    return out


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial confidence interval for k successes out of n."""
    lower = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    upper = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lower), float(upper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", choices=["mlp", "cnn", "mobilenet"])
    source.add_argument(
        "--confusion-matrix",
        default="116,0,0,0,304,13,0,40,815",  # MobileNetV2, notebook run
        help="9 comma-separated counts, row-major, class order COVID19/NORMAL/PNEUMONIA",
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument(
        "--output", default=os.path.join(METRICS_DIR, "confidence_intervals.csv")
    )
    args = parser.parse_args()

    if args.model:
        # heavy imports only when predicting from a checkpoint
        import tensorflow as tf

        from data_preprocessing import load_split
        from evaluate import prepare_inputs

        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{args.model}.keras"))
        X_test, y_true, _ = load_split(os.path.join(args.data_dir, "test"))
        y_pred = np.argmax(model.predict(prepare_inputs(args.model, X_test), verbose=0), axis=1)
        source_label = f"{args.model} checkpoint"
    else:
        cm = np.array([int(v) for v in args.confusion_matrix.split(",")]).reshape(
            N_CLASSES, N_CLASSES
        )
        y_true, y_pred = pairs_from_confusion_matrix(cm)
        source_label = "confusion matrix"

    print(f"Source: {source_label}  |  n = {len(y_true)}  |  bootstrap B = {args.n_boot}")
    point = metrics_from_pairs(y_true, y_pred)
    boot = bootstrap_intervals(y_true, y_pred, n_boot=args.n_boot)

    covid_n = int((y_true == COVID_IDX).sum())
    covid_k = int(((y_true == COVID_IDX) & (y_pred == COVID_IDX)).sum())
    cp_lo, cp_hi = clopper_pearson(covid_k, covid_n)

    rows = [
        ("Accuracy (bootstrap)", point["accuracy"], *boot["accuracy"][1:]),
        ("Macro F1 (bootstrap)", point["macro_f1"], *boot["macro_f1"][1:]),
        ("COVID-19 Recall (bootstrap)", point["covid_recall"], *boot["covid_recall"][1:]),
        (f"COVID-19 Recall (Clopper-Pearson exact, {covid_k}/{covid_n})",
         point["covid_recall"], cp_lo, cp_hi),
    ]

    ensure_dirs()
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Mean", "95% Lower Bound", "95% Upper Bound"])
        for name, mean, lo, hi in rows:
            writer.writerow([name, f"{mean:.4f}", f"{lo:.4f}", f"{hi:.4f}"])

    print(f"\n{'Metric':<52} {'Mean':>8} {'95% CI':>20}")
    print("-" * 84)
    for name, mean, lo, hi in rows:
        print(f"{name:<52} {mean:>8.4f}   [{lo:.4f}, {hi:.4f}]")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
