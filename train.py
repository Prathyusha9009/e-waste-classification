"""Train the e-waste classifier (EfficientNetV2B0, two-stage transfer learning).

Usage:  python train.py --data modified-dataset
"""
import argparse, hashlib, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow.keras import layers

IMG, BATCH, SEED = 128, 32, 42


def digest(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_split(root, classes, seen):
    """Return (paths, labels), skipping byte-identical copies of images already used."""
    paths, labels = [], []
    for label, name in enumerate(classes):
        for p in sorted((root / name).glob("*.jpg")):
            d = digest(p)
            if d not in seen:
                seen.add(d)
                paths.append(str(p))
                labels.append(label)
    return paths, labels


def make_ds(paths, labels, training=False):
    def load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        # Pixels stay in [0, 255]: Keras EfficientNetV2 rescales internally.
        return tf.image.resize(img, (IMG, IMG)), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="modified-dataset")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--fine-tune-epochs", type=int, default=10)
    ap.add_argument("--weights", default="imagenet", help="'none' only for a quick code test")
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    data = Path(args.data)
    classes = sorted(p.name for p in (data / "train").iterdir() if p.is_dir())
    # Test is read first, then val, so duplicates are removed from train (not from test).
    seen = set()
    test = list_split(data / "test", classes, seen)
    val = list_split(data / "val", classes, seen)
    train = list_split(data / "train", classes, seen)
    print(f"train={len(train[0])} val={len(val[0])} test={len(test[0])}")

    train_ds = make_ds(*train, training=True)
    val_ds, test_ds = make_ds(*val), make_ds(*test)

    base = tf.keras.applications.EfficientNetV2B0(
        include_top=False, input_shape=(IMG, IMG, 3),
        weights=None if args.weights == "none" else args.weights)
    base.trainable = False

    inputs = layers.Input((IMG, IMG, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = base(x, training=False)  # keeps BatchNorm statistics frozen
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(classes), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    def fit(lr, epochs):
        model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
        stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
        return model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[stop]).history

    print("Stage 1: train the classification head")
    h1 = fit(1e-3, args.epochs)
    print("Stage 2: fine-tune the top of the backbone")
    base.trainable = True
    for layer in base.layers[:100]:
        layer.trainable = False
    h2 = fit(1e-5, args.fine_tune_epochs)

    model.save("ewaste_model.keras")
    Path("class_names.json").write_text(json.dumps(classes))

    out = Path("reports")
    out.mkdir(exist_ok=True)
    y_true = np.array(test[1])
    y_pred = model.predict(test_ds).argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                   target_names=classes, digits=3, zero_division=0)
    print(report)
    (out / "classification_report.txt").write_text(report)

    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(classes)), display_labels=classes,
        xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        ax.plot(h1[key] + h2[key], label="train")
        ax.plot(h1["val_" + key] + h2["val_" + key], label="validation")
        ax.axvline(len(h1[key]) - 0.5, ls="--", c="gray")
        ax.set_title(key)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
