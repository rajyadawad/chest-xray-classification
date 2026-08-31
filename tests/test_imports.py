"""Smoke tests: every module imports cleanly without the dataset present."""

import importlib

import pytest

MODULES = ["utils", "data_preprocessing", "train", "evaluate", "gradcam", "bootstrap_ci"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_constants_consistent() -> None:
    """CLASSES must stay alphabetical — it mirrors LabelEncoder's sort order.

    The original notebook had a bug where a differently-ordered class list
    swapped the NORMAL/PNEUMONIA rows of a classification report. This test
    pins the contract that prevents a regression.
    """
    from utils import CLASSES

    assert CLASSES == sorted(CLASSES)
    assert CLASSES == ["COVID19", "NORMAL", "PNEUMONIA"]
