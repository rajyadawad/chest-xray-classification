"""Train a chest X-ray classifier (MLP, custom CNN or MobileNetV2).

Usage:
    python src/train.py --model mobilenet --data-dir archive/Data
    python src/train.py --model cnn --epochs 50

Trained models are saved to models/<name>.keras and training curves to
results/figures/.
"""

import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    MaxPooling2D,
    RandomContrast,
    RandomRotation,
    RandomZoom,
)
from tensorflow.keras.models import Sequential

from data_preprocessing import load_dataset
from utils import (
    DEFAULT_DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    SEED,
    ensure_dirs,
    plot_training_curves,
    seed_everything,
)

CNN_IMG = 96  # custom CNN input resolution
TL_IMG = 224  # MobileNetV2 input resolution


def build_mlp(input_dim: int) -> Model:
    """Pixel-vector MLP baseline: [15, 25, 25, 20] hidden ReLU layers."""
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(15, activation="relu"),
            Dense(25, activation="relu"),
            Dense(25, activation="relu"),
            Dense(20, activation="relu"),
            Dense(3, activation="softmax"),
        ],
        name="MLP_Classifier",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn() -> Model:
    """4-block VGG-style CNN with light augmentation and BatchNorm."""
    inp = Input(shape=(CNN_IMG, CNN_IMG, 1))
    x = RandomRotation(factor=0.03)(inp)
    x = RandomZoom(height_factor=(-0.05, 0.05))(x)
    x = RandomContrast(factor=0.10)(x)
    for filters, dropout, double in [
        (32, 0.10, True),
        (64, 0.15, True),
        (128, 0.20, True),
        (256, 0.20, False),
    ]:
        for _ in range(2 if double else 1):
            x = Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
            x = BatchNormalization()(x)
            x = Activation("relu")(x)
        x = MaxPooling2D((2, 2))(x)
        x = Dropout(dropout)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.30)(x)
    out = Dense(3, activation="softmax")(x)
    model = Model(inp, out, name="CNN_Classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def preprocess_for_mobilenet(X: np.ndarray) -> np.ndarray:
    """Grayscale (N,H,W,1) in [0,1] -> MobileNetV2-ready (N,224,224,3) in [-1,1]."""
    X_rgb = tf.image.grayscale_to_rgb(tf.constant(X, dtype=tf.float32))
    X_res = tf.image.resize(X_rgb, [TL_IMG, TL_IMG]) * 255.0
    return tf.keras.applications.mobilenet_v2.preprocess_input(X_res).numpy()


def train_mlp(data, epochs):
    X_train = data["X_train"].reshape(len(data["X_train"]), -1)
    X_val = data["X_val"].reshape(len(data["X_val"]), -1)
    model = build_mlp(X_train.shape[1])
    history = model.fit(
        X_train,
        data["y_train"],
        validation_data=(X_val, data["y_val"]),
        epochs=epochs,
        batch_size=32,
        class_weight=data["class_weights"],
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=1,
    )
    return model, history


def train_cnn(data, epochs):
    X_train = tf.image.resize(data["X_train"], [CNN_IMG, CNN_IMG]).numpy()
    X_val = tf.image.resize(data["X_val"], [CNN_IMG, CNN_IMG]).numpy()
    # boost the minority COVID-19 class (label 0) beyond balanced weighting
    weights = dict(data["class_weights"])
    weights[0] *= 1.5
    model = build_cnn()
    history = model.fit(
        X_train,
        data["y_train"],
        validation_data=(X_val, data["y_val"]),
        epochs=epochs,
        batch_size=64,
        class_weight=weights,
        callbacks=[
            EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
        ],
        verbose=1,
    )
    return model, history


def train_mobilenet(data, epochs):
    """Two-phase fine-tuning: frozen-base head training, then unfreeze top 30 layers."""
    X_train = preprocess_for_mobilenet(data["X_train"])
    X_val = preprocess_for_mobilenet(data["X_val"])
    weights = dict(data["class_weights"])
    weights[0] *= 1.5

    base = MobileNetV2(input_shape=(TL_IMG, TL_IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(3, activation="softmax")(x)
    model = Model(base.input, out, name="MobileNetV2_Transfer")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Phase 1 - training classification head (base frozen)")
    model.fit(
        X_train,
        data["y_train"],
        validation_data=(X_val, data["y_val"]),
        epochs=min(10, epochs),
        batch_size=32,
        class_weight=weights,
        callbacks=[EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)],
        verbose=1,
    )

    print("Phase 2 - fine-tuning last 30 base layers")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train,
        data["y_train"],
        validation_data=(X_val, data["y_val"]),
        epochs=epochs,
        batch_size=32,
        class_weight=weights,
        callbacks=[
            EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-8),
        ],
        verbose=1,
    )
    return model, history


TRAINERS = {"mlp": train_mlp, "cnn": train_cnn, "mobilenet": train_mobilenet}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TRAINERS, default="mobilenet")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()
    data = load_dataset(args.data_dir)
    model, history = TRAINERS[args.model](data, args.epochs)

    model_path = os.path.join(MODELS_DIR, f"{args.model}.keras")
    model.save(model_path)
    plot_training_curves(
        history,
        f"{args.model} training history",
        os.path.join(FIGURES_DIR, f"{args.model}_training_curves.png"),
    )
    print(f"\nModel saved to {model_path}")
    print(f"Run: python src/evaluate.py --model {args.model}")


if __name__ == "__main__":
    main()
