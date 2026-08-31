"""CLI smoke tests: every script parses arguments and exits cleanly on --help.

These run each entry point in a subprocess, which also exercises the full
import chain (TensorFlow, OpenCV, scikit-learn) without needing the dataset.
"""

import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = [
    "data_preprocessing.py",
    "train.py",
    "evaluate.py",
    "gradcam.py",
    "bootstrap_ci.py",
]


def run_script(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "src", script), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_exits_zero(script: str) -> None:
    result = run_script(script, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_train_rejects_unknown_model() -> None:
    result = run_script("train.py", "--model", "resnet")
    assert result.returncode == 2  # argparse usage error
    assert "invalid choice" in result.stderr


def test_bootstrap_ci_from_confusion_matrix(tmp_path) -> None:
    """End-to-end statistics run from a tiny confusion matrix (no model needed)."""
    out = tmp_path / "ci.csv"
    result = run_script(
        "bootstrap_ci.py",
        "--confusion-matrix", "10,0,0,1,8,1,0,2,12",
        "--n-boot", "200",
        "--output", str(out),
    )
    assert result.returncode == 0, result.stderr
    text = out.read_text()
    assert "Accuracy" in text and "COVID-19 Recall" in text
