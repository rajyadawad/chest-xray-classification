"""Grad-CAM explainability for the trained MobileNetV2 classifier.

Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017) highlights
the image regions that most influenced the model's prediction. In a medical
setting this is a basic safety check: the network should attend to lung
fields, not to annotations, electrodes or image borders.

Usage:
    python src/gradcam.py                 # 2 test images per class
    python src/gradcam.py --per-class 3

Outputs results/figures/gradcam_examples.png (and a copy in assets/).
"""

import argparse
import os
import shutil

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data_preprocessing import load_split
from train import preprocess_for_mobilenet
from utils import (
    DEFAULT_DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    REPO_ROOT,
    SEED,
    ensure_dirs,
    seed_everything,
)


def find_last_conv_layer(model: tf.keras.Model) -> str:
    """Return the name of the last layer with a 4-D (spatial) output."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        if shape is not None and len(layer.output.shape) == 4:
            return layer.name
    raise ValueError("No 4-D convolutional layer found in the model.")


def compute_gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    conv_layer_name: str,
    class_index: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute a Grad-CAM heatmap for one preprocessed image.

    Args:
        model: trained classifier.
        image: single preprocessed input of shape (H, W, C).
        conv_layer_name: layer whose activations are explained.
        class_index: class to explain; defaults to the predicted class.

    Returns:
        (heatmap in [0, 1] at conv-layer resolution, explained class index,
        softmax confidence for that class).
    """
    grad_model = tf.keras.Model(
        model.input, [model.get_layer(conv_layer_name).output, model.output]
    )
    x = tf.expand_dims(tf.constant(image, dtype=tf.float32), axis=0)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        class_score = preds[:, class_index]

    grads = tape.gradient(class_score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # channel importance
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)  # keep only positive evidence
    heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    return heatmap.numpy(), class_index, float(preds[0, class_index])


def overlay_heatmap(gray_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    """Blend a [0,1] heatmap (JET colourmap) over a [0,1] grayscale image."""
    h, w = gray_img.shape[:2]
    hm = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_color = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB) / 255.0
    base = np.repeat(gray_img[..., None], 3, axis=-1)
    return np.clip((1 - alpha) * base + alpha * hm_color, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", default=os.path.join(MODELS_DIR, "mobilenet.keras"))
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(
            f"{args.model_path} not found - train it first: python src/train.py --model mobilenet"
        )
    model = tf.keras.models.load_model(args.model_path)
    conv_layer = find_last_conv_layer(model)
    print(f"Explaining layer: {conv_layer}")

    print("Loading test set:")
    X_test, y_test, le = load_split(os.path.join(args.data_dir, "test"))

    # deterministic sample selection: first N test images of each class
    rng = np.random.default_rng(SEED)
    sample_idx: list[int] = []
    for cls_idx in range(len(le.classes_)):
        cls_positions = np.where(y_test == cls_idx)[0]
        sample_idx.extend(rng.choice(cls_positions, size=args.per_class, replace=False))

    n = len(sample_idx)
    fig, axes = plt.subplots(3, n, figsize=(2.4 * n, 7.6))
    fig.suptitle(
        "Grad-CAM — Where MobileNetV2 Looks When Classifying Chest X-rays",
        fontsize=14, fontweight="bold",
    )
    for col, idx in enumerate(sample_idx):
        gray = X_test[idx, :, :, 0]
        x_prep = preprocess_for_mobilenet(X_test[idx : idx + 1])[0]
        heatmap, pred_idx, conf = compute_gradcam(model, x_prep, conv_layer)
        true_name, pred_name = le.classes_[y_test[idx]], le.classes_[pred_idx]
        correct = pred_idx == y_test[idx]

        axes[0, col].imshow(gray, cmap="gray")
        axes[0, col].set_title(
            f"True: {true_name}\nPred: {pred_name} ({conf:.0%})",
            fontsize=9, color="darkgreen" if correct else "darkred",
        )
        axes[1, col].imshow(cv2.resize(heatmap, gray.shape[::-1]), cmap="jet")
        axes[2, col].imshow(overlay_heatmap(gray, heatmap))
        for row in range(3):
            axes[row, col].axis("off")

    for row, label in enumerate(["Original", "Grad-CAM\nheatmap", "Overlay"]):
        axes[row, 0].text(
            -0.18, 0.5, label, transform=axes[row, 0].transAxes,
            fontsize=11, fontweight="bold", va="center", ha="center", rotation=90,
        )

    plt.tight_layout(rect=[0.02, 0, 1, 0.96])
    out_path = os.path.join(FIGURES_DIR, "gradcam_examples.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.copy(out_path, os.path.join(REPO_ROOT, "assets", "gradcam_examples.png"))
    print(f"Saved {out_path} (+ assets/gradcam_examples.png)")


if __name__ == "__main__":
    main()
