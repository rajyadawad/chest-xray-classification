"""Dataset loading and pre-processing.

Pipeline (identical to the notebook): read grayscale -> resize 150x150
(INTER_AREA) -> float32 / 255 -> add channel dim -> shuffle -> stratified
80/20 train/validation split with balanced class weights.
"""

import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight

from utils import CLASSES, DEFAULT_DATA_DIR, SEED

IMG_SIZE = (150, 150)
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def load_split(
    split_dir: str, img_size: tuple[int, int] = IMG_SIZE
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Load one dataset split (train/ or test/) into arrays.

    Returns X of shape (N, H, W, 1) in [0, 1], integer labels y, and the
    fitted LabelEncoder.
    """
    images, labels = [], []
    for cls in CLASSES:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(
                f"Class folder not found: {cls_dir}. See docs/dataset.md."
            )
        loaded = 0
        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith(VALID_EXTENSIONS):
                continue
            img = cv2.imread(os.path.join(cls_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (img_size[1], img_size[0]), interpolation=cv2.INTER_AREA)
            images.append(np.expand_dims(img.astype(np.float32) / 255.0, axis=-1))
            labels.append(cls)
            loaded += 1
        print(f"  Loaded {loaded:>5} images from class '{cls}'")

    X = np.array(images, dtype=np.float32)
    le = LabelEncoder().fit(CLASSES)
    y = le.transform(labels)
    X, y = shuffle(X, y, random_state=SEED)
    return X, y, le


def load_dataset(data_dir: str = DEFAULT_DATA_DIR, val_size: float = 0.20) -> dict:
    """Load train/test splits and carve a stratified validation set.

    Returns a dict with X_train, X_val, X_test, y_train, y_val, y_test,
    label_encoder and class_weights (inverse-frequency, for Keras fit()).
    """
    print(f"Loading dataset from {os.path.abspath(data_dir)}")
    print("Training set:")
    X_train_full, y_train_full, le = load_split(os.path.join(data_dir, "train"))
    print("Test set:")
    X_test, y_test, _ = load_split(os.path.join(data_dir, "test"))

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=SEED,
        stratify=y_train_full,
    )

    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = dict(enumerate(weights))

    print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")
    print(f"Class weights: { {k: round(v, 3) for k, v in class_weights.items()} }")
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "label_encoder": le,
        "class_weights": class_weights,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load and summarise the dataset.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    load_dataset(args.data_dir)
