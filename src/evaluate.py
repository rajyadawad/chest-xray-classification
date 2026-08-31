"""Evaluate a trained model on the held-out test set.

Usage:
    python src/evaluate.py --model mobilenet
    python src/evaluate.py --model mobilenet --save-samples 12

Writes the classification report to results/metrics/<model>_report.txt, the
confusion matrix to results/figures/<model>_confusion_matrix.png and (with
--save-samples) a labelled prediction grid to results/figures/ and assets/.
"""

import argparse
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from data_preprocessing import load_split
from train import CNN_IMG, preprocess_for_mobilenet
from utils import (
    DEFAULT_DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SEED,
    ensure_dirs,
    plot_confusion_matrix,
    seed_everything,
)


def plot_sample_predictions(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    n_samples: int,
    out_path: str,
    seed: int = SEED,
) -> None:
    """Save a grid of test images with true label, prediction and confidence."""
    rng = np.random.default_rng(seed)
    # balanced sample across classes, topped up randomly if needed
    idx: list[int] = []
    per_class = max(1, n_samples // len(class_names))
    for cls in range(len(class_names)):
        pool = np.where(y_true == cls)[0]
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    remaining = np.setdiff1d(np.arange(len(y_true)), idx)
    if len(idx) < n_samples:
        idx.extend(rng.choice(remaining, size=n_samples - len(idx), replace=False))
    idx = idx[:n_samples]

    cols = 4
    rows = int(np.ceil(n_samples / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.4 * rows))
    fig.suptitle("Sample Test-Set Predictions — MobileNetV2", fontsize=14, fontweight="bold")
    for ax, i in zip(axes.flat, idx):
        confidence = probs[i, y_pred[i]]
        correct = y_pred[i] == y_true[i]
        ax.imshow(X[i, :, :, 0], cmap="gray")
        ax.set_title(
            f"True: {class_names[y_true[i]]}\n"
            f"Pred: {class_names[y_pred[i]]} ({confidence:.1%})",
            fontsize=9.5,
            color="darkgreen" if correct else "darkred",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("green" if correct else "red")
            spine.set_linewidth(2.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(idx):]:
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def prepare_inputs(model_name: str, X: np.ndarray) -> np.ndarray:
    if model_name == "mlp":
        return X.reshape(len(X), -1)
    if model_name == "cnn":
        return tf.image.resize(X, [CNN_IMG, CNN_IMG]).numpy()
    if model_name == "mobilenet":
        return preprocess_for_mobilenet(X)
    raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mlp", "cnn", "mobilenet"], default="mobilenet")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--save-samples", type=int, default=0, metavar="N",
        help="also save a grid of N labelled sample predictions",
    )
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()

    model_path = os.path.join(MODELS_DIR, f"{args.model}.keras")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found - train it first: python src/train.py --model {args.model}"
        )
    model = tf.keras.models.load_model(model_path)

    print("Loading test set:")
    X_test, y_test, le = load_split(os.path.join(args.data_dir, "test"))
    X_in = prepare_inputs(args.model, X_test)

    probs = model.predict(X_in, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    covid_idx = int(le.transform(["COVID19"])[0])
    accuracy = accuracy_score(y_test, y_pred)
    covid_recall = recall_score(y_test, y_pred, labels=[covid_idx], average="macro")
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, target_names=le.classes_, digits=4)
    cm = confusion_matrix(y_test, y_pred)

    summary = (
        f"Model           : {args.model}\n"
        f"Test accuracy   : {accuracy:.4f}\n"
        f"COVID-19 recall : {covid_recall:.4f}\n"
        f"Macro F1        : {macro_f1:.4f}\n\n"
        f"{report}\n\nConfusion matrix (rows=true, cols=predicted, "
        f"order={[str(c) for c in le.classes_]}):\n{cm}\n"
    )
    print(summary)

    report_path = os.path.join(METRICS_DIR, f"{args.model}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(summary)
    plot_confusion_matrix(
        cm,
        f"{args.model} - Confusion Matrix (Test Set)",
        os.path.join(FIGURES_DIR, f"{args.model}_confusion_matrix.png"),
        class_names=list(le.classes_),
    )
    print(f"Report saved to {report_path}")

    if args.save_samples:
        samples_path = os.path.join(FIGURES_DIR, "sample_predictions.png")
        plot_sample_predictions(
            X_test, y_test, y_pred, probs, list(le.classes_),
            args.save_samples, samples_path,
        )
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        shutil.copy(samples_path, os.path.join(repo_root, "assets", "sample_predictions.png"))
        print(f"Sample predictions saved to {samples_path} (+ assets copy)")


if __name__ == "__main__":
    main()
