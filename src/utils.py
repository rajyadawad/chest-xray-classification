"""Shared utilities: reproducibility, paths and plotting helpers."""

import os
import random

import matplotlib

matplotlib.use("Agg")  # safe for headless / CLI use
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

SEED = 42
CLASSES = ["COVID19", "NORMAL", "PNEUMONIA"]  # LabelEncoder (alphabetical) order

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.environ.get(
    "XRAY_DATA_DIR", os.path.join(REPO_ROOT, "archive", "Data")
)
MODELS_DIR = os.path.join(REPO_ROOT, "models")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")


def seed_everything(seed: int = SEED) -> None:
    """Fix all sources of randomness (Python, NumPy and TensorFlow)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    for d in (MODELS_DIR, FIGURES_DIR, METRICS_DIR):
        os.makedirs(d, exist_ok=True)


def plot_confusion_matrix(cm, title: str, out_path: str, class_names=CLASSES) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="grey",
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history, title: str, out_path: str) -> None:
    """Plot loss/accuracy curves from a Keras History object."""
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(title, fontweight="bold")
    ax1.plot(epochs, h["loss"], "b-o", markersize=4, label="Train loss")
    ax1.plot(epochs, h["val_loss"], "r-o", markersize=4, label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax2.plot(epochs, h["accuracy"], "b-o", markersize=4, label="Train accuracy")
    ax2.plot(epochs, h["val_accuracy"], "r-o", markersize=4, label="Val accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
