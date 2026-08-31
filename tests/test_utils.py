"""Unit tests for src/utils.py helpers (no dataset required)."""

import os
from types import SimpleNamespace

import numpy as np

from utils import plot_confusion_matrix, plot_training_curves, seed_everything


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = np.random.rand(5)
    seed_everything(123)
    second = np.random.rand(5)
    np.testing.assert_array_equal(first, second)


def test_seed_everything_sets_hash_seed() -> None:
    seed_everything(99)
    assert os.environ["PYTHONHASHSEED"] == "99"


def test_plot_confusion_matrix_writes_png(tmp_path) -> None:
    out = tmp_path / "cm.png"
    plot_confusion_matrix([[5, 1, 0], [0, 6, 1], [1, 0, 7]], "test", str(out))
    assert out.exists() and out.stat().st_size > 1000


def test_plot_training_curves_writes_png(tmp_path) -> None:
    history = SimpleNamespace(
        history={
            "loss": [1.0, 0.6, 0.4],
            "val_loss": [1.1, 0.8, 0.7],
            "accuracy": [0.5, 0.7, 0.8],
            "val_accuracy": [0.5, 0.6, 0.7],
        }
    )
    out = tmp_path / "curves.png"
    plot_training_curves(history, "test", str(out))
    assert out.exists() and out.stat().st_size > 1000
