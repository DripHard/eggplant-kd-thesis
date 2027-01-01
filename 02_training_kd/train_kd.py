"""Teacher (ResNet50) and Knowledge Distillation (MobileNetV2) training script.

Supports:
- Full Teacher -> Student response-based Knowledge Distillation (default)
- Standalone MobileNetV2 baseline training for color-space ablation (--baseline_only)
- v2 opt-in improvements: --version_tag, --use_class_weights, --label_smoothing,
  --color_safe_aug, and Validation Macro F1 checkpointing.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras

# Allow importing 01_preprocessing/color_spaces.py from any working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
PREPROC_DIR = REPO_ROOT / "01_preprocessing"
if str(PREPROC_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROC_DIR))

from color_spaces import SUPPORTED_COLOR_MODES, transform_color_space  # noqa: E402

IMG_SIZE = 224
CLASS_NAMES = [
    "Healthy",
    "Cercospora_Leaf_Spot",
    "Bacterial_Leaf_Spot",
    "Bacterial_Blight",
    "Powdery_Mildew",
    "Mosaic_Virus",
    "Little_Leaf",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)


def set_global_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def resolve_filepath(filepath: str) -> str:
    path = Path(filepath)
    if path.exists():
        return str(path)
    alt = REPO_ROOT / filepath
    if alt.exists():
        return str(alt)
    return str(path)


def load_splits_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"filepath", "label", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"splits CSV is missing required columns: {missing}")

    unknown_labels = set(df["label"].unique()) - set(CLASS_NAMES)
    if unknown_labels:
        raise ValueError(f"Unexpected class labels in CSV: {unknown_labels}")

    df = df.copy()
    df["filepath"] = df["filepath"].apply(resolve_filepath)
    df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(np.int32)
    return df


def build_augmentation_pipeline(color_safe: bool = False) -> keras.Sequential:
    if color_safe:
        return keras.Sequential(
            [
                keras.layers.RandomFlip("horizontal_and_vertical"),
                keras.layers.RandomRotation(0.15),
                keras.layers.RandomZoom(0.15),
                keras.layers.RandomContrast(factor=0.1),
            ],
            name="data_augmentation_color_safe",
        )
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.15),
            keras.layers.RandomZoom(0.15),
            keras.layers.RandomBrightness(factor=0.15, value_range=(0.0, 255.0)),
            keras.layers.RandomContrast(factor=0.15),
        ],
        name="data_augmentation",
    )


def make_dataset(
    df_split: pd.DataFrame,
    color_mode: str,
    batch_size: int = 32,
    training: bool = False,
    color_safe_aug: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    filepaths = df_split["filepath"].to_numpy(dtype=str)
    labels = df_split["label_idx"].to_numpy(dtype=np.int32)

    def _load_and_transform(path_bytes: bytes) -> np.ndarray:
        path_str = path_bytes.decode("utf-8") if isinstance(path_bytes, bytes) else str(path_bytes)
        img_bgr = cv2.imread(path_str)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {path_str}")
        transformed = transform_color_space(img_bgr, mode=color_mode, size=IMG_SIZE)
        return transformed.astype(np.float32)

    def _tf_load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = tf.numpy_function(_load_and_transform, [path], tf.float32)
        img.set_shape((IMG_SIZE, IMG_SIZE, 3))
        label.set_shape(())
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    ds = ds.map(_tf_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()

    if training:
        aug = build_augmentation_pipeline(color_safe=color_safe_aug)
        ds = ds.shuffle(buffer_size=len(df_split), seed=seed, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)

    return ds.prefetch(tf.data.AUTOTUNE)


def compute_balanced_class_weights(df_train: pd.DataFrame) -> np.ndarray:
    y_train = df_train["label_idx"].to_numpy(dtype=np.int32)
    classes = np.arange(NUM_CLASSES, dtype=np.int32)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    print("\nBalanced Class Weights (train split):")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name:22s}: {weights[idx]:.4f}")
    return weights.astype(np.float32)


def make_supervised_ce_loss(
    num_classes: int = NUM_CLASSES,
    label_smoothing: float = 0.0,
    class_weights: Optional[np.ndarray] = None,
):
    """Build a supervised cross-entropy loss supporting optional label smoothing & class weights."""
    cw_tensor = (
        tf.constant(class_weights, dtype=tf.float32)
        if class_weights is not None
        else None
    )

    def loss_fn(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        if label_smoothing > 0.0:
            y_oh = tf.one_hot(y_int, depth=num_classes, dtype=tf.float32)
            per_sample = keras.losses.categorical_crossentropy(
                y_oh,
                y_pred,
                from_logits=True,
                label_smoothing=label_smoothing,
            )
        else:
            per_sample = keras.losses.sparse_categorical_crossentropy(
                y_int,
                y_pred,
                from_logits=True,
            )

        if cw_tensor is not None:
            sample_w = tf.gather(cw_tensor, y_int)
            return tf.reduce_mean(per_sample * sample_w)
        return tf.reduce_mean(per_sample)

    return loss_fn


def build_teacher_resnet50(num_classes: int = NUM_CLASSES) -> Tuple[keras.Model, keras.Model]:
    """Build ImageNet-pretrained ResNet50 teacher outputting raw logits."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
    x = keras.applications.resnet50.preprocess_input(inputs)
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False
    x = base_model(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.5, name="dropout")(x)
    logits = keras.layers.Dense(num_classes, activation=None, name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name="resnet50_teacher")
    return model, base_model


def build_student_mobilenetv2(num_classes: int = NUM_CLASSES) -> Tuple[keras.Model, keras.Model]:
    """Build ImageNet-pretrained MobileNetV2 (alpha=1.0) student outputting raw logits."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
    # Equivalent to mobilenet_v2.preprocess_input: maps [0, 255] -> [-1, 1]
    # Native Rescaling layer ensures clean Keras 3 serialization and TFLite INT8 export.
    x = keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
    base_model = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        alpha=1.0,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False
    x = base_model(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.5, name="dropout")(x)
    logits = keras.layers.Dense(num_classes, activation=None, name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name="mobilenetv2_student")
    return model, base_model


def unfreeze_top_layers(base_model: keras.Model, num_layers: int) -> None:
    """Unfreeze the top `num_layers` of `base_model`, keeping BatchNorm layers frozen."""
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - num_layers)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    for layer in base_model.layers[freeze_until:]:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


class ValMacroF1Checkpoint(keras.callbacks.Callback):
    """Computes val_macro_f1 each epoch and retains the best weights of `target_model`."""

    def __init__(self, target_model: keras.Model, val_ds: tf.data.Dataset, label: str = "Model"):
        super().__init__()
        self.target_model = target_model
        self.val_ds = val_ds
        self.label = label
        self.best_f1 = -1.0
        self.best_epoch = -1
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_true_list = []
        y_pred_list = []
        for x_batch, y_batch in self.val_ds:
            logits = self.target_model(x_batch, training=False).numpy()
            y_true_list.append(y_batch.numpy())
            y_pred_list.append(np.argmax(logits, axis=1))

        y_true = np.concatenate(y_true_list, axis=0)
        y_pred = np.concatenate(y_pred_list, axis=0)
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        logs["val_macro_f1"] = val_f1

        if val_f1 > self.best_f1:
            self.best_f1 = val_f1
            self.best_epoch = epoch + 1
            self.best_weights = self.target_model.get_weights()
            print(f" - val_macro_f1: {val_f1:.4f} (new best for {self.label})")
        else:
            print(f" - val_macro_f1: {val_f1:.4f} (best: {self.best_f1:.4f} @ ep {self.best_epoch})")

    def restore_best(self) -> None:
        if self.best_weights is not None:
            self.target_model.set_weights(self.best_weights)
            print(
                f"[{self.label}] Restored best weights from epoch {self.best_epoch} "
                f"(val_macro_f1={self.best_f1:.4f})"
            )


class Distiller(keras.Model):
    """Response-based Knowledge Distillation wrapper.

    Loss:
        alpha * KL(softmax(t / T), softmax(s / T)) * T^2 + (1 - alpha) * CE(y, s)
    """

    def __init__(self, student: keras.Model, teacher: keras.Model):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.teacher.trainable = False

        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.student_loss_tracker = keras.metrics.Mean(name="student_loss")
        self.distillation_loss_tracker = keras.metrics.Mean(name="distillation_loss")
        self.accuracy_metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.student_loss_tracker,
            self.distillation_loss_tracker,
            self.accuracy_metric,
        ]

    def compile(
        self,
        optimizer,
        student_loss_fn,
        distillation_loss_fn,
        alpha: float = 0.5,
        temperature: float = 4.0,
    ):
        super().compile(optimizer=optimizer)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def train_step(self, data):
        x, y = data
        teacher_logits = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            student_logits = self.student(x, training=True)

            student_loss = self.student_loss_fn(y, student_logits)
            distillation_loss = self.distillation_loss_fn(
                tf.nn.softmax(teacher_logits / self.temperature, axis=-1),
                tf.nn.softmax(student_logits / self.temperature, axis=-1),
            ) * (self.temperature ** 2)

            loss = self.alpha * distillation_loss + (1.0 - self.alpha) * student_loss

        trainable_vars = self.student.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        self.total_loss_tracker.update_state(loss)
        self.student_loss_tracker.update_state(student_loss)
        self.distillation_loss_tracker.update_state(distillation_loss)
        self.accuracy_metric.update_state(y, student_logits)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        student_logits = self.student(x, training=False)
        student_loss = self.student_loss_fn(y, student_logits)

        self.student_loss_tracker.update_state(student_loss)
        self.accuracy_metric.update_state(y, student_logits)

        return {
            "student_loss": self.student_loss_tracker.result(),
            "accuracy": self.accuracy_metric.result(),
        }


def train_standalone_model(
    model: keras.Model,
    base_model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    warmup_epochs: int,
    finetune_epochs: int,
    unfreeze_layers: int,
    steps_per_epoch: int,
    label: str,
    ce_loss,
) -> keras.Model:
    """Two-stage training: frozen-base warmup (Adam 1e-3) + selective unfreezing (CosineDecay 1e-4 -> 1e-6)."""
    # Stage 1: Warm-up with frozen base
    print(f"\n[{label}] Stage 1: Warm-up ({warmup_epochs} epochs, frozen base, lr=1e-3)")
    base_model.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=ce_loss,
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    if warmup_epochs > 0:
        model.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs, verbose=1)

    # Stage 2: Selective unfreezing with CosineDecay (1e-4 -> 1e-6)
    print(
        f"\n[{label}] Stage 2: Fine-tuning ({finetune_epochs} epochs, "
        f"top {unfreeze_layers} layers unfrozen, CosineDecay 1e-4 -> 1e-6)"
    )
    unfreeze_top_layers(base_model, unfreeze_layers)
    decay_steps = max(1, finetune_epochs * steps_per_epoch)
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=decay_steps,
        alpha=1e-2,  # 1e-4 * 1e-2 = 1e-6 final learning rate
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=ce_loss,
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    f1_ckpt = ValMacroF1Checkpoint(target_model=model, val_ds=val_ds, label=label)
    if finetune_epochs > 0:
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=finetune_epochs,
            callbacks=[f1_ckpt],
            verbose=1,
        )
        f1_ckpt.restore_best()

    return model


def train_distilled_student(
    student: keras.Model,
    student_base: keras.Model,
    teacher: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    warmup_epochs: int,
    finetune_epochs: int,
    temp: float,
    alpha: float,
    steps_per_epoch: int,
    student_loss_fn,
) -> keras.Model:
    """Two-stage KD training for MobileNetV2 student using frozen ResNet50 teacher."""
    distillation_loss_fn = keras.losses.KLDivergence()
    distiller = Distiller(student=student, teacher=teacher)

    # Stage 1: Warm-up with frozen student base
    print(
        f"\n[Student KD] Stage 1: Warm-up ({warmup_epochs} epochs, frozen base, "
        f"lr=1e-3, T={temp}, alpha={alpha})"
    )
    student_base.trainable = False
    distiller.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        student_loss_fn=student_loss_fn,
        distillation_loss_fn=distillation_loss_fn,
        alpha=alpha,
        temperature=temp,
    )
    if warmup_epochs > 0:
        distiller.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs, verbose=1)

    # Stage 2: Selective unfreezing (top 40 layers for MobileNetV2) with CosineDecay (1e-4 -> 1e-6)
    print(
        f"\n[Student KD] Stage 2: Fine-tuning ({finetune_epochs} epochs, "
        f"top 40 layers unfrozen, CosineDecay 1e-4 -> 1e-6, T={temp}, alpha={alpha})"
    )
    unfreeze_top_layers(student_base, 40)
    decay_steps = max(1, finetune_epochs * steps_per_epoch)
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=decay_steps,
        alpha=1e-2,  # 1e-4 * 1e-2 = 1e-6 final learning rate
    )
    distiller.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        student_loss_fn=student_loss_fn,
        distillation_loss_fn=distillation_loss_fn,
        alpha=alpha,
        temperature=temp,
    )
    f1_ckpt = ValMacroF1Checkpoint(target_model=student, val_ds=val_ds, label="Student KD")
    if finetune_epochs > 0:
        distiller.fit(
            train_ds,
            validation_data=val_ds,
            epochs=finetune_epochs,
            callbacks=[f1_ckpt],
            verbose=1,
        )
        f1_ckpt.restore_best()

    return student


def evaluate_model(model: keras.Model, test_ds: tf.data.Dataset) -> Dict[str, float]:
    y_true_list = []
    y_pred_list = []

    for x_batch, y_batch in test_ds:
        logits = model.predict(x_batch, verbose=0)
        preds = np.argmax(logits, axis=1)
        y_true_list.append(y_batch.numpy())
        y_pred_list.append(preds)

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    print("\nTest Classification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )
    return metrics


def log_results(results_csv: Path, row: Dict[str, object]) -> None:
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "version_tag",
        "model_type",
        "color_mode",
        "temp",
        "alpha",
        "warmup_epochs",
        "finetune_epochs",
        "use_class_weights",
        "label_smoothing",
        "color_safe_aug",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "model_path",
    ]

    if results_csv.exists() and results_csv.stat().st_size > 0:
        with open(results_csv, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)

        if existing_fields != fieldnames:
            merged_fields = list(existing_fields)
            for col in fieldnames:
                if col not in merged_fields:
                    merged_fields.append(col)
            with open(results_csv, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_fields)
                writer.writeheader()
                for old_row in existing_rows:
                    writer.writerow(old_row)
                writer.writerow(row)
        else:
            with open(results_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)
    else:
        with open(results_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)

    print(f"Logged metrics to {results_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResNet50 teacher and MobileNetV2 student via Knowledge Distillation."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="01_preprocessing/splits.csv",
        help="Path to splits.csv.",
    )
    parser.add_argument(
        "--color_mode",
        type=str,
        default="rgb",
        choices=list(SUPPORTED_COLOR_MODES),
        help="Color space transformation mode.",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=4.0,
        help="Distillation temperature T (default: 4.0).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="KD loss weight alpha (default: 0.5).",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=8,
        help="Number of frozen-base warm-up epochs (default: 8).",
    )
    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=20,
        help="Number of selective-unfreezing fine-tune epochs (default: 20).",
    )
    parser.add_argument(
        "--baseline_only",
        action="store_true",
        help="Train MobileNetV2 without KD (for color-space ablation).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="02_training_kd/checkpoints",
        help="Directory to save trained .keras models.",
    )
    parser.add_argument(
        "--version_tag",
        type=str,
        default="v1",
        help="Version tag appended to saved checkpoints and logged to results.csv (default: v1).",
    )
    parser.add_argument(
        "--use_class_weights",
        action="store_true",
        help="Apply balanced class weights computed on the train split to Teacher and Student CE loss.",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor for supervised CE loss (default: 0.0; recommended v2: 0.05).",
    )
    parser.add_argument(
        "--color_safe_aug",
        action="store_true",
        help="Use geometric + mild contrast (0.1) augmentations without brightness/hue jitter.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training and evaluation batch size (default: 32).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = REPO_ROOT / "02_training_kd" / "results.csv"

    df = load_splits_dataframe(args.csv)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print(
        f"Loaded splits from {args.csv} | version_tag={args.version_tag} | "
        f"color_mode={args.color_mode} | train={len(df_train)}, val={len(df_val)}, test={len(df_test)}"
    )
    print(
        f"Options: use_class_weights={args.use_class_weights}, "
        f"label_smoothing={args.label_smoothing}, color_safe_aug={args.color_safe_aug}"
    )

    class_weights = compute_balanced_class_weights(df_train) if args.use_class_weights else None
    supervised_ce_loss = make_supervised_ce_loss(
        num_classes=NUM_CLASSES,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights,
    )

    train_ds = make_dataset(
        df_train,
        args.color_mode,
        batch_size=args.batch_size,
        training=True,
        color_safe_aug=args.color_safe_aug,
        seed=args.seed,
    )
    val_ds = make_dataset(
        df_val,
        args.color_mode,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )
    test_ds = make_dataset(
        df_test,
        args.color_mode,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )
    steps_per_epoch = int(np.ceil(len(df_train) / args.batch_size))
    tag_suffix = f"_{args.version_tag}" if args.version_tag else ""

    if args.baseline_only:
        student, student_base = build_student_mobilenetv2(NUM_CLASSES)
        student = train_standalone_model(
            model=student,
            base_model=student_base,
            train_ds=train_ds,
            val_ds=val_ds,
            warmup_epochs=args.warmup_epochs,
            finetune_epochs=args.finetune_epochs,
            unfreeze_layers=40,
            steps_per_epoch=steps_per_epoch,
            label=f"MobileNetV2 Baseline ({args.color_mode}, {args.version_tag})",
            ce_loss=supervised_ce_loss,
        )
        metrics = evaluate_model(student, test_ds)
        model_path = out_dir / f"mobilenetv2_baseline_{args.color_mode}{tag_suffix}.keras"
        student.save(model_path)
        print(f"Saved baseline student model to {model_path}")

        log_results(
            results_csv,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "version_tag": args.version_tag,
                "model_type": "mobilenetv2_baseline",
                "color_mode": args.color_mode,
                "temp": "",
                "alpha": "",
                "warmup_epochs": args.warmup_epochs,
                "finetune_epochs": args.finetune_epochs,
                "use_class_weights": args.use_class_weights,
                "label_smoothing": args.label_smoothing,
                "color_safe_aug": args.color_safe_aug,
                "accuracy": f"{metrics['accuracy']:.6f}",
                "macro_precision": f"{metrics['macro_precision']:.6f}",
                "macro_recall": f"{metrics['macro_recall']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "model_path": str(model_path.as_posix()),
            },
        )
        return

    # Full Knowledge Distillation pipeline:
    # 1. Train ResNet50 Teacher
    teacher, teacher_base = build_teacher_resnet50(NUM_CLASSES)
    teacher = train_standalone_model(
        model=teacher,
        base_model=teacher_base,
        train_ds=train_ds,
        val_ds=val_ds,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        unfreeze_layers=30,
        steps_per_epoch=steps_per_epoch,
        label=f"ResNet50 Teacher ({args.color_mode}, {args.version_tag})",
        ce_loss=supervised_ce_loss,
    )
    teacher_metrics = evaluate_model(teacher, test_ds)
    teacher_path = out_dir / f"resnet50_teacher_{args.color_mode}{tag_suffix}.keras"
    teacher.save(teacher_path)
    print(f"Saved teacher model to {teacher_path}")

    log_results(
        results_csv,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "version_tag": args.version_tag,
            "model_type": "resnet50_teacher",
            "color_mode": args.color_mode,
            "temp": "",
            "alpha": "",
            "warmup_epochs": args.warmup_epochs,
            "finetune_epochs": args.finetune_epochs,
            "use_class_weights": args.use_class_weights,
            "label_smoothing": args.label_smoothing,
            "color_safe_aug": args.color_safe_aug,
            "accuracy": f"{teacher_metrics['accuracy']:.6f}",
            "macro_precision": f"{teacher_metrics['macro_precision']:.6f}",
            "macro_recall": f"{teacher_metrics['macro_recall']:.6f}",
            "macro_f1": f"{teacher_metrics['macro_f1']:.6f}",
            "model_path": str(teacher_path.as_posix()),
        },
    )

    # 2. Train MobileNetV2 Student with Knowledge Distillation
    student, student_base = build_student_mobilenetv2(NUM_CLASSES)
    student = train_distilled_student(
        student=student,
        student_base=student_base,
        teacher=teacher,
        train_ds=train_ds,
        val_ds=val_ds,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        temp=args.temp,
        alpha=args.alpha,
        steps_per_epoch=steps_per_epoch,
        student_loss_fn=supervised_ce_loss,
    )
    student_metrics = evaluate_model(student, test_ds)
    student_path = (
        out_dir / f"mobilenetv2_kd_{args.color_mode}_T{args.temp}_a{args.alpha}{tag_suffix}.keras"
    )
    student.save(student_path)
    print(f"Saved distilled student model to {student_path}")

    log_results(
        results_csv,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "version_tag": args.version_tag,
            "model_type": "mobilenetv2_kd",
            "color_mode": args.color_mode,
            "temp": args.temp,
            "alpha": args.alpha,
            "warmup_epochs": args.warmup_epochs,
            "finetune_epochs": args.finetune_epochs,
            "use_class_weights": args.use_class_weights,
            "label_smoothing": args.label_smoothing,
            "color_safe_aug": args.color_safe_aug,
            "accuracy": f"{student_metrics['accuracy']:.6f}",
            "macro_precision": f"{student_metrics['macro_precision']:.6f}",
            "macro_recall": f"{student_metrics['macro_recall']:.6f}",
            "macro_f1": f"{student_metrics['macro_f1']:.6f}",
            "model_path": str(student_path.as_posix()),
        },
    )


if __name__ == "__main__":
    main()
