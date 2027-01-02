"""Teacher (ResNet50 / ConvNeXtSmall / EfficientNetV2S / 3-Teacher Ensemble)
and Knowledge Distillation (MobileNetV2) training script.

Supports:
- v1 defaults: ResNet50 -> MobileNetV2 KD (or --baseline_only) at 224x224
- v2 opt-in flags: --version_tag, --use_class_weights, --label_smoothing,
  --color_safe_aug, Validation Macro F1 checkpointing
- v3 opt-in flags: --teacher_arch (resnet50|convnext_small|efficientnetv2_s|ensemble),
  --freeze_bn, --class_weight_power, --mixup_alpha, --weight_decay (AdamW + Dropout 0.35),
  2-epoch linear warmup into CosineDecay (1e-4 -> 1e-6), and --img_size.
"""

import argparse
import csv
import gc
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
TEACHER_ARCH_CHOICES = ("resnet50", "convnext_small", "efficientnetv2_s", "ensemble")
ENSEMBLE_MEMBERS = ("convnext_small", "efficientnetv2_s", "resnet50")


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


def apply_mixup_batch(
    x: tf.Tensor,
    y: tf.Tensor,
    num_classes: int,
    alpha: float,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Apply in-batch MixUp Beta(alpha, alpha) returning (x_mix, y_mix_onehot)."""
    batch_size = tf.shape(x)[0]
    g1 = tf.random.gamma(shape=[batch_size], alpha=alpha, beta=1.0, dtype=tf.float32)
    g2 = tf.random.gamma(shape=[batch_size], alpha=alpha, beta=1.0, dtype=tf.float32)
    lam = g1 / tf.maximum(g1 + g2, 1e-7)

    indices = tf.random.shuffle(tf.range(batch_size))
    x_shuffled = tf.gather(x, indices)

    lam_x = tf.reshape(lam, [batch_size, 1, 1, 1])
    x_mix = lam_x * tf.cast(x, tf.float32) + (1.0 - lam_x) * tf.cast(x_shuffled, tf.float32)

    if y.shape.rank == 2:
        y_oh = tf.cast(y, tf.float32)
    else:
        y_oh = tf.one_hot(tf.cast(tf.reshape(y, [-1]), tf.int32), depth=num_classes, dtype=tf.float32)
    y_shuffled = tf.gather(y_oh, indices)
    lam_y = tf.reshape(lam, [batch_size, 1])
    y_mix = lam_y * y_oh + (1.0 - lam_y) * y_shuffled

    return x_mix, y_mix


def make_dataset(
    df_split: pd.DataFrame,
    color_mode: str,
    img_size: int = 224,
    batch_size: int = 32,
    training: bool = False,
    color_safe_aug: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset outputting [0, 255] float32 images and int32 labels."""
    filepaths = df_split["filepath"].to_numpy(dtype=str)
    labels = df_split["label_idx"].to_numpy(dtype=np.int32)

    def _load_and_transform(path_bytes: bytes) -> np.ndarray:
        path_str = path_bytes.decode("utf-8") if isinstance(path_bytes, bytes) else str(path_bytes)
        img_bgr = cv2.imread(path_str)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {path_str}")
        transformed = transform_color_space(img_bgr, mode=color_mode, size=img_size)
        return transformed.astype(np.float32)

    def _tf_load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = tf.numpy_function(_load_and_transform, [path], tf.float32)
        img.set_shape((img_size, img_size, 3))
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


def compute_balanced_class_weights(
    df_train: pd.DataFrame,
    power: float = 1.0,
) -> np.ndarray:
    """Compute balanced class weights on train, optionally tempered by `w ** power` and re-normalized."""
    y_train = df_train["label_idx"].to_numpy(dtype=np.int32)
    classes = np.arange(NUM_CLASSES, dtype=np.int32)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    if power != 1.0:
        weights = np.power(weights, power)
        weights = weights / np.mean(weights)

    print(f"\nBalanced Class Weights (train split, power={power}):")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name:22s}: {weights[idx]:.4f}")
    return weights.astype(np.float32)


def make_supervised_ce_loss(
    num_classes: int = NUM_CLASSES,
    label_smoothing: float = 0.0,
    class_weights: Optional[np.ndarray] = None,
):
    """Build supervised CE loss supporting both 1D integer and 2D MixUp soft targets,
    optional label smoothing, and optional class weights.
    """
    cw_tensor = (
        tf.constant(class_weights, dtype=tf.float32)
        if class_weights is not None
        else None
    )

    def loss_fn(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if y_true.shape.rank == 2:
            y_soft = tf.cast(y_true, tf.float32)
            per_sample = keras.losses.categorical_crossentropy(
                y_soft,
                y_pred,
                from_logits=True,
                label_smoothing=label_smoothing,
            )
            if cw_tensor is not None:
                sample_w = tf.reduce_sum(y_soft * cw_tensor, axis=-1)
                return tf.reduce_mean(per_sample * sample_w)
            return tf.reduce_mean(per_sample)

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


@keras.utils.register_keras_serializable(package="eggplant_kd")
class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup from `min_lr` to `peak_lr`, followed by CosineDecay to `min_lr`."""

    def __init__(
        self,
        peak_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
    ):
        super().__init__()
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(max(0, warmup_steps))
        self.total_steps = int(max(1, total_steps))

    def __call__(self, step):
        step_f = tf.cast(step, tf.float32)
        peak = tf.cast(self.peak_lr, tf.float32)
        min_lr = tf.cast(self.min_lr, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        decay_steps = tf.cast(max(1, self.total_steps - self.warmup_steps), tf.float32)

        def _warmup():
            ratio = step_f / tf.maximum(warmup, 1.0)
            return min_lr + (peak - min_lr) * ratio

        def _cosine():
            progress = tf.minimum(1.0, (step_f - warmup) / decay_steps)
            cosine = 0.5 * (1.0 + tf.cos(tf.constant(np.pi, dtype=tf.float32) * progress))
            return min_lr + (peak - min_lr) * cosine

        if self.warmup_steps > 0:
            return tf.cond(step_f < warmup, _warmup, _cosine)
        return _cosine()

    def get_config(self) -> Dict[str, object]:
        return {
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
        }


def build_resnet50_caffe_preprocess_layer() -> keras.layers.Conv2D:
    """Native Keras 1x1 Conv2D performing exact ResNet50 Caffe preprocessing:
    RGB -> BGR channel flip and mean subtraction [103.939, 116.779, 123.68].
    Avoids Lambda layers so .keras and TFLite serialization stay 100% Keras 3-safe.
    """
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 2, 0] = 1.0  # out[0] = B (in[2])
    kernel[0, 0, 1, 1] = 1.0  # out[1] = G (in[1])
    kernel[0, 0, 0, 2] = 1.0  # out[2] = R (in[0])
    bias = np.array([-103.939, -116.779, -123.68], dtype=np.float32)

    return keras.layers.Conv2D(
        filters=3,
        kernel_size=1,
        strides=1,
        padding="valid",
        use_bias=True,
        trainable=False,
        kernel_initializer=keras.initializers.Constant(kernel),
        bias_initializer=keras.initializers.Constant(bias),
        name="resnet50_caffe_preprocess",
    )


def build_teacher_model(
    arch: str,
    img_size: int = 224,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.5,
) -> Tuple[keras.Model, keras.Model]:
    """Build an ImageNet-pretrained teacher accepting [0, 255] float32 inputs and outputting raw logits."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_image")

    if arch == "resnet50":
        x = build_resnet50_caffe_preprocess_layer()(inputs)
        base_model = keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=(img_size, img_size, 3),
        )
    elif arch == "convnext_small":
        x = inputs
        base_model = keras.applications.ConvNeXtSmall(
            include_top=False,
            include_preprocessing=True,
            weights="imagenet",
            input_shape=(img_size, img_size, 3),
        )
    elif arch == "efficientnetv2_s":
        x = inputs
        base_model = keras.applications.EfficientNetV2S(
            include_top=False,
            include_preprocessing=True,
            weights="imagenet",
            input_shape=(img_size, img_size, 3),
        )
    else:
        raise ValueError(f"Unsupported single teacher architecture: '{arch}'")

    base_model.trainable = False
    x = base_model(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout_rate, name="dropout")(x)
    logits = keras.layers.Dense(num_classes, activation=None, dtype="float32", name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name=f"{arch}_teacher")
    return model, base_model


def build_ensemble_teacher(teachers: List[keras.Model], img_size: int = 224) -> keras.Model:
    """Build a frozen wrapper model returning averaged logits across all teachers (training=False)."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="ensemble_input")
    logits_list = []
    for teacher in teachers:
        teacher.trainable = False
        logits_list.append(teacher(inputs, training=False))
    avg_logits = keras.layers.Average(dtype="float32", name="ensemble_avg_logits")(logits_list)
    ensemble = keras.Model(inputs=inputs, outputs=avg_logits, name="ensemble_teacher")
    ensemble.trainable = False
    return ensemble


def build_student_mobilenetv2(
    img_size: int = 224,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.5,
) -> Tuple[keras.Model, keras.Model]:
    """Build ImageNet-pretrained MobileNetV2 (alpha=1.0) student outputting raw logits."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="input_image")
    # Native Rescaling maps [0, 255] -> [-1, 1], keeping Android TFLite [0, 255] contract exact.
    x = keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
    base_model = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        alpha=1.0,
        input_shape=(img_size, img_size, 3),
    )
    base_model.trainable = False
    x = base_model(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout_rate, name="dropout")(x)
    logits = keras.layers.Dense(num_classes, activation=None, dtype="float32", name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name="mobilenetv2_student")
    return model, base_model


def export_clean_float32_student(
    student: keras.Model,
    img_size: int,
    num_classes: int,
    dropout_rate: float,
) -> keras.Model:
    """Rebuild MobileNetV2 student under float32 policy and copy trained weights for TFLite safety."""
    prev_policy = keras.mixed_precision.global_policy()
    if prev_policy.name == "float32":
        return student
    try:
        keras.mixed_precision.set_global_policy("float32")
        fp32_student, _ = build_student_mobilenetv2(
            img_size=img_size,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )
        fp32_student.set_weights(student.get_weights())
        print("[Mixed Precision] Rebuilt clean float32 MobileNetV2 student for .keras/TFLite export.")
        return fp32_student
    finally:
        keras.mixed_precision.set_global_policy(prev_policy)


def _freeze_batchnorm_recursive(layer: keras.layers.Layer) -> None:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = False
    if hasattr(layer, "layers"):
        for sub in layer.layers:
            _freeze_batchnorm_recursive(sub)


def unfreeze_backbone(
    base_model: keras.Model,
    num_layers: Optional[int] = None,
    unfreeze_ratio: Optional[float] = None,
    freeze_bn: bool = True,
) -> int:
    """Unfreeze the top layers of `base_model`, strictly freezing all BatchNorm layers if requested."""
    total_layers = len(base_model.layers)
    if unfreeze_ratio is not None:
        n_unfreeze = max(1, int(round(total_layers * unfreeze_ratio)))
    elif num_layers is not None:
        n_unfreeze = max(1, min(total_layers, num_layers))
    else:
        n_unfreeze = total_layers

    base_model.trainable = True
    freeze_until = max(0, total_layers - n_unfreeze)

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    for layer in base_model.layers[freeze_until:]:
        layer.trainable = True
        if freeze_bn:
            _freeze_batchnorm_recursive(layer)

    if freeze_bn:
        # Defensive pass across the entire backbone to guarantee zero unfrozen BN layers
        _freeze_batchnorm_recursive(base_model)

    return n_unfreeze


class ValMacroF1Checkpoint(keras.callbacks.Callback):
    """Computes val_macro_f1 each epoch and retains the best weights of `target_model`."""

    def __init__(self, target_model: keras.Model, val_ds: tf.data.Dataset, label: str = "Model"):
        super().__init__()
        self.target_model = target_model
        self.val_ds = val_ds
        self.label = label
        self.best_f1 = -1.0
        self.best_epoch = 0
        self.best_weights = None

    def _compute_val_f1(self) -> float:
        y_true_list = []
        y_pred_list = []
        for x_batch, y_batch in self.val_ds:
            logits = self.target_model(x_batch, training=False).numpy()
            y_true_list.append(y_batch.numpy())
            y_pred_list.append(np.argmax(logits, axis=1))
        y_true = np.concatenate(y_true_list, axis=0)
        y_pred = np.concatenate(y_pred_list, axis=0)
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    def on_train_begin(self, logs=None):
        val_f1 = self._compute_val_f1()
        self.best_f1 = val_f1
        self.best_epoch = 0
        self.best_weights = self.target_model.get_weights()
        print(f"[{self.label}] Stage 2 baseline val_macro_f1 (before ep 1): {val_f1:.4f}")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_f1 = self._compute_val_f1()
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
    """Response-based Knowledge Distillation wrapper supporting in-batch MixUp.

    Loss:
        alpha * KL(softmax(t(x_mix) / T), softmax(s(x_mix) / T)) * T^2 + (1 - alpha) * CE(y_mix, s(x_mix))
    """

    def __init__(self, student: keras.Model, teacher: keras.Model, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.num_classes = num_classes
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
        mixup_alpha: float = 0.0,
        jit_compile: bool = False,
    ):
        super().compile(optimizer=optimizer, jit_compile=jit_compile)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.mixup_alpha = float(mixup_alpha)

    def train_step(self, data):
        x, y = data
        if self.mixup_alpha > 0.0:
            x_in, y_target = apply_mixup_batch(x, y, self.num_classes, self.mixup_alpha)
            y_acc = tf.argmax(y_target, axis=-1)
        else:
            x_in, y_target = x, y
            y_acc = y

        teacher_logits = tf.cast(self.teacher(x_in, training=False), tf.float32)

        with tf.GradientTape() as tape:
            student_logits = tf.cast(self.student(x_in, training=True), tf.float32)

            student_loss = tf.cast(self.student_loss_fn(y_target, student_logits), tf.float32)
            distillation_loss = tf.cast(
                self.distillation_loss_fn(
                    tf.nn.softmax(teacher_logits / self.temperature, axis=-1),
                    tf.nn.softmax(student_logits / self.temperature, axis=-1),
                )
                * (self.temperature ** 2),
                tf.float32,
            )

            loss = self.alpha * distillation_loss + (1.0 - self.alpha) * student_loss
            loss_for_grad = (
                self.optimizer.scale_loss(loss)
                if hasattr(self.optimizer, "scale_loss")
                else loss
            )

        trainable_vars = self.student.trainable_variables
        gradients = tape.gradient(loss_for_grad, trainable_vars)
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        self.total_loss_tracker.update_state(loss)
        self.student_loss_tracker.update_state(student_loss)
        self.distillation_loss_tracker.update_state(distillation_loss)
        self.accuracy_metric.update_state(y_acc, student_logits)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        student_logits = tf.cast(self.student(x, training=False), tf.float32)
        student_loss = tf.cast(self.student_loss_fn(y, student_logits), tf.float32)

        self.student_loss_tracker.update_state(student_loss)
        self.accuracy_metric.update_state(y, student_logits)

        return {
            "student_loss": self.student_loss_tracker.result(),
            "accuracy": self.accuracy_metric.result(),
        }


def build_stage2_optimizer(
    finetune_epochs: int,
    steps_per_epoch: int,
    weight_decay: float,
    use_warmup_cosine: bool,
):
    total_steps = max(1, finetune_epochs * steps_per_epoch)
    if use_warmup_cosine:
        warmup_steps = min(2 * steps_per_epoch, max(0, total_steps - 1))
        lr_schedule = WarmupCosineDecay(
            peak_lr=1e-4,
            min_lr=1e-6,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
    else:
        lr_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1e-4,
            decay_steps=total_steps,
            alpha=1e-2,  # 1e-4 -> 1e-6
        )

    if weight_decay > 0.0:
        return keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=weight_decay)
    return keras.optimizers.Adam(learning_rate=lr_schedule)


def train_standalone_model(
    model: keras.Model,
    base_model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    warmup_epochs: int,
    finetune_epochs: int,
    steps_per_epoch: int,
    label: str,
    ce_loss,
    unfreeze_layers: Optional[int] = None,
    unfreeze_ratio: Optional[float] = None,
    freeze_bn: bool = True,
    mixup_alpha: float = 0.0,
    weight_decay: float = 0.0,
) -> keras.Model:
    """Two-stage training: frozen-base warmup + selective unfreezing with Val Macro F1 checkpointing."""
    if mixup_alpha > 0.0:
        fit_train_ds = train_ds.map(
            lambda x, y: apply_mixup_batch(x, y, NUM_CLASSES, mixup_alpha),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        fit_val_ds = val_ds.map(
            lambda x, y: (x, tf.one_hot(tf.cast(y, tf.int32), NUM_CLASSES, dtype=tf.float32)),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        acc_metric_fn = lambda: keras.metrics.CategoricalAccuracy(name="accuracy")
    else:
        fit_train_ds = train_ds
        fit_val_ds = val_ds
        acc_metric_fn = lambda: keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    # Stage 1: Warm-up with frozen base
    print(f"\n[{label}] Stage 1: Warm-up ({warmup_epochs} epochs, frozen base, lr=1e-3, mixup={mixup_alpha})")
    base_model.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=ce_loss,
        metrics=[acc_metric_fn()],
    )
    if warmup_epochs > 0:
        model.fit(fit_train_ds, validation_data=fit_val_ds, epochs=warmup_epochs, verbose=1)

    # Stage 2: Selective unfreezing
    n_unfrozen = unfreeze_backbone(
        base_model,
        num_layers=unfreeze_layers,
        unfreeze_ratio=unfreeze_ratio,
        freeze_bn=freeze_bn,
    )
    use_warmup_cosine = (weight_decay > 0.0) or (finetune_epochs > 20)
    opt_name = f"AdamW(wd={weight_decay})" if weight_decay > 0.0 else "Adam"
    sched_desc = "2-ep linear warmup + CosineDecay(1e-4->1e-6)" if use_warmup_cosine else "CosineDecay(1e-4->1e-6)"
    print(
        f"\n[{label}] Stage 2: Fine-tuning ({finetune_epochs} epochs, "
        f"top {n_unfrozen}/{len(base_model.layers)} layers unfrozen, freeze_bn={freeze_bn}, "
        f"{opt_name}, {sched_desc})"
    )

    stage2_opt = build_stage2_optimizer(
        finetune_epochs=finetune_epochs,
        steps_per_epoch=steps_per_epoch,
        weight_decay=weight_decay,
        use_warmup_cosine=use_warmup_cosine,
    )
    model.compile(
        optimizer=stage2_opt,
        loss=ce_loss,
        metrics=[acc_metric_fn()],
    )
    f1_ckpt = ValMacroF1Checkpoint(target_model=model, val_ds=val_ds, label=label)
    if finetune_epochs > 0:
        model.fit(
            fit_train_ds,
            validation_data=fit_val_ds,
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
    unfreeze_layers: int = 40,
    freeze_bn: bool = True,
    mixup_alpha: float = 0.0,
    weight_decay: float = 0.0,
) -> keras.Model:
    """Two-stage KD training for MobileNetV2 student using frozen teacher(s)."""
    distillation_loss_fn = keras.losses.KLDivergence()
    distiller = Distiller(student=student, teacher=teacher, num_classes=NUM_CLASSES)

    # Stage 1: Warm-up with frozen student base
    print(
        f"\n[Student KD] Stage 1: Warm-up ({warmup_epochs} epochs, frozen base, "
        f"lr=1e-3, T={temp}, alpha={alpha}, mixup={mixup_alpha})"
    )
    student_base.trainable = False
    distiller.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        student_loss_fn=student_loss_fn,
        distillation_loss_fn=distillation_loss_fn,
        alpha=alpha,
        temperature=temp,
        mixup_alpha=mixup_alpha,
        jit_compile=False,
    )
    if warmup_epochs > 0:
        distiller.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs, verbose=1)

    # Stage 2: Selective unfreezing
    n_unfrozen = unfreeze_backbone(
        student_base,
        num_layers=unfreeze_layers,
        freeze_bn=freeze_bn,
    )
    use_warmup_cosine = (weight_decay > 0.0) or (finetune_epochs > 20)
    opt_name = f"AdamW(wd={weight_decay})" if weight_decay > 0.0 else "Adam"
    sched_desc = "2-ep linear warmup + CosineDecay(1e-4->1e-6)" if use_warmup_cosine else "CosineDecay(1e-4->1e-6)"
    print(
        f"\n[Student KD] Stage 2: Fine-tuning ({finetune_epochs} epochs, "
        f"top {n_unfrozen}/{len(student_base.layers)} layers unfrozen, freeze_bn={freeze_bn}, "
        f"{opt_name}, {sched_desc}, T={temp}, alpha={alpha}, mixup={mixup_alpha})"
    )

    stage2_opt = build_stage2_optimizer(
        finetune_epochs=finetune_epochs,
        steps_per_epoch=steps_per_epoch,
        weight_decay=weight_decay,
        use_warmup_cosine=use_warmup_cosine,
    )
    distiller.compile(
        optimizer=stage2_opt,
        student_loss_fn=student_loss_fn,
        distillation_loss_fn=distillation_loss_fn,
        alpha=alpha,
        temperature=temp,
        mixup_alpha=mixup_alpha,
        jit_compile=False,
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


def evaluate_model(model: keras.Model, test_ds: tf.data.Dataset, label: str = "Model") -> Dict[str, float]:
    y_true_list = []
    y_pred_list = []

    for x_batch, y_batch in test_ds:
        logits = tf.cast(model(x_batch, training=False), tf.float32).numpy()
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

    print(
        f"\n[{label}] Test Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )
    print("Test Classification Report:")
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
        "teacher_arch",
        "img_size",
        "color_mode",
        "temp",
        "alpha",
        "warmup_epochs",
        "finetune_epochs",
        "use_class_weights",
        "class_weight_power",
        "label_smoothing",
        "color_safe_aug",
        "freeze_bn",
        "mixup_alpha",
        "weight_decay",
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
        description="Train Teacher(s) and MobileNetV2 Student via Knowledge Distillation."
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
        "--teacher_arch",
        type=str,
        default="resnet50",
        choices=list(TEACHER_ARCH_CHOICES),
        help="Teacher architecture: resnet50, convnext_small, efficientnetv2_s, or ensemble.",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Input spatial resolution (default: 224).",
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
        "--class_weight_power",
        type=float,
        default=1.0,
        help="Exponent tempering for balanced class weights: w = (w**p) / mean (default: 1.0; v3: 0.5).",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor for supervised CE loss (default: 0.0; v2/v3: 0.05).",
    )
    parser.add_argument(
        "--color_safe_aug",
        action="store_true",
        help="Use geometric + mild contrast (0.1) augmentations without brightness/hue jitter.",
    )
    parser.add_argument(
        "--freeze_bn",
        action="store_true",
        help="Unfreeze deeper blocks (top 60%% teachers / top 80 MobileNetV2) while strictly freezing all BatchNorm layers.",
    )
    parser.add_argument(
        "--mixup_alpha",
        type=float,
        default=0.0,
        help="In-batch MixUp Beta(alpha, alpha) parameter (default: 0.0; v3: 0.2).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="AdamW weight decay in Stage 2 and Dropout(0.35) head when > 0 (default: 0.0; v3: 1e-4).",
    )
    parser.add_argument(
        "--reuse_teachers",
        action="store_true",
        help="If a teacher .keras checkpoint already exists in --out_dir, load it instead of retraining.",
    )
    parser.add_argument(
        "--mixed_precision",
        action="store_true",
        help="Enable mixed_float16 policy (with float32 heads/KD loss and clean float32 student export).",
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


def make_result_row(
    args: argparse.Namespace,
    model_type: str,
    teacher_arch: str,
    metrics: Dict[str, float],
    model_path: str,
    temp: object = "",
    alpha: object = "",
) -> Dict[str, object]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "version_tag": args.version_tag,
        "model_type": model_type,
        "teacher_arch": teacher_arch,
        "img_size": args.img_size,
        "color_mode": args.color_mode,
        "temp": temp,
        "alpha": alpha,
        "warmup_epochs": args.warmup_epochs,
        "finetune_epochs": args.finetune_epochs,
        "use_class_weights": args.use_class_weights,
        "class_weight_power": args.class_weight_power if args.use_class_weights else "",
        "label_smoothing": args.label_smoothing,
        "color_safe_aug": args.color_safe_aug,
        "freeze_bn": args.freeze_bn,
        "mixup_alpha": args.mixup_alpha,
        "weight_decay": args.weight_decay,
        "accuracy": f"{metrics['accuracy']:.6f}",
        "macro_precision": f"{metrics['macro_precision']:.6f}",
        "macro_recall": f"{metrics['macro_recall']:.6f}",
        "macro_f1": f"{metrics['macro_f1']:.6f}",
        "model_path": model_path,
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("[Mixed Precision] Enabled global policy: mixed_float16 (float32 heads & KD loss)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = REPO_ROOT / "02_training_kd" / "results.csv"

    df = load_splits_dataframe(args.csv)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    dropout_rate = 0.35 if args.weight_decay > 0.0 else 0.5
    teacher_unfreeze_ratio = 0.60 if args.freeze_bn else None
    teacher_unfreeze_layers = None if args.freeze_bn else 30
    student_unfreeze_layers = 80 if args.freeze_bn else 40

    print(
        f"Loaded splits from {args.csv} | version_tag={args.version_tag} | "
        f"teacher_arch={args.teacher_arch} | img_size={args.img_size} | "
        f"color_mode={args.color_mode} | train={len(df_train)}, val={len(df_val)}, test={len(df_test)}"
    )
    print(
        f"Options: use_class_weights={args.use_class_weights} (power={args.class_weight_power}), "
        f"label_smoothing={args.label_smoothing}, color_safe_aug={args.color_safe_aug}, "
        f"freeze_bn={args.freeze_bn}, mixup_alpha={args.mixup_alpha}, "
        f"weight_decay={args.weight_decay}, dropout={dropout_rate}"
    )

    class_weights = (
        compute_balanced_class_weights(df_train, power=args.class_weight_power)
        if args.use_class_weights
        else None
    )
    supervised_ce_loss = make_supervised_ce_loss(
        num_classes=NUM_CLASSES,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights,
    )

    train_ds = make_dataset(
        df_train,
        args.color_mode,
        img_size=args.img_size,
        batch_size=args.batch_size,
        training=True,
        color_safe_aug=args.color_safe_aug,
        seed=args.seed,
    )
    val_ds = make_dataset(
        df_val,
        args.color_mode,
        img_size=args.img_size,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )
    test_ds = make_dataset(
        df_test,
        args.color_mode,
        img_size=args.img_size,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )
    steps_per_epoch = int(np.ceil(len(df_train) / args.batch_size))
    tag_suffix = f"_{args.version_tag}" if args.version_tag else ""

    if args.baseline_only:
        student, student_base = build_student_mobilenetv2(
            img_size=args.img_size,
            num_classes=NUM_CLASSES,
            dropout_rate=dropout_rate,
        )
        student = train_standalone_model(
            model=student,
            base_model=student_base,
            train_ds=train_ds,
            val_ds=val_ds,
            warmup_epochs=args.warmup_epochs,
            finetune_epochs=args.finetune_epochs,
            steps_per_epoch=steps_per_epoch,
            label=f"MobileNetV2 Baseline ({args.color_mode}, {args.version_tag})",
            ce_loss=supervised_ce_loss,
            unfreeze_layers=student_unfreeze_layers,
            freeze_bn=True,
            mixup_alpha=args.mixup_alpha,
            weight_decay=args.weight_decay,
        )
        metrics = evaluate_model(student, test_ds, label="MobileNetV2 Baseline")
        model_path = out_dir / f"mobilenetv2_baseline_{args.color_mode}{tag_suffix}.keras"
        student_to_save = export_clean_float32_student(
            student,
            img_size=args.img_size,
            num_classes=NUM_CLASSES,
            dropout_rate=dropout_rate,
        )
        student_to_save.save(model_path)
        print(f"Saved baseline student model to {model_path}")

        log_results(
            results_csv,
            make_result_row(
                args=args,
                model_type="mobilenetv2_baseline",
                teacher_arch="none",
                metrics=metrics,
                model_path=str(model_path.as_posix()),
            ),
        )
        return

    # 1. Train (or reuse) Teacher(s)
    if args.teacher_arch == "ensemble":
        trained_teachers: List[keras.Model] = []
        for member_arch in ENSEMBLE_MEMBERS:
            t_path = out_dir / f"{member_arch}_teacher_{args.color_mode}{tag_suffix}.keras"
            if args.reuse_teachers and t_path.exists():
                print(f"\n[Reuse Teacher] Loading existing {member_arch} checkpoint from {t_path}")
                t_model = keras.models.load_model(t_path, compile=False)
                t_model.trainable = False
                evaluate_model(t_model, test_ds, label=f"{member_arch} Teacher (Reused)")
            else:
                t_model, t_base = build_teacher_model(
                    arch=member_arch,
                    img_size=args.img_size,
                    num_classes=NUM_CLASSES,
                    dropout_rate=dropout_rate,
                )
                t_model = train_standalone_model(
                    model=t_model,
                    base_model=t_base,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    warmup_epochs=args.warmup_epochs,
                    finetune_epochs=args.finetune_epochs,
                    steps_per_epoch=steps_per_epoch,
                    label=f"{member_arch} Teacher ({args.color_mode}, {args.version_tag})",
                    ce_loss=supervised_ce_loss,
                    unfreeze_layers=teacher_unfreeze_layers,
                    unfreeze_ratio=teacher_unfreeze_ratio,
                    freeze_bn=True,
                    mixup_alpha=args.mixup_alpha,
                    weight_decay=args.weight_decay,
                )
                t_metrics = evaluate_model(t_model, test_ds, label=f"{member_arch} Teacher")
                t_model.save(t_path)
                print(f"Saved {member_arch} teacher model to {t_path}")

                log_results(
                    results_csv,
                    make_result_row(
                        args=args,
                        model_type=f"{member_arch}_teacher",
                        teacher_arch=member_arch,
                        metrics=t_metrics,
                        model_path=str(t_path.as_posix()),
                    ),
                )
                t_model.trainable = False
            trained_teachers.append(t_model)
            gc.collect()

        distill_teacher = build_ensemble_teacher(trained_teachers, img_size=args.img_size)
        ens_metrics = evaluate_model(distill_teacher, test_ds, label="3-Teacher Ensemble")
        log_results(
            results_csv,
            make_result_row(
                args=args,
                model_type="ensemble_teacher",
                teacher_arch="ensemble",
                metrics=ens_metrics,
                model_path="ensemble(" + ",".join(ENSEMBLE_MEMBERS) + ")",
            ),
        )
    else:
        teacher_path = out_dir / f"{args.teacher_arch}_teacher_{args.color_mode}{tag_suffix}.keras"
        if args.reuse_teachers and teacher_path.exists():
            print(f"\n[Reuse Teacher] Loading existing {args.teacher_arch} checkpoint from {teacher_path}")
            teacher = keras.models.load_model(teacher_path, compile=False)
            teacher.trainable = False
            evaluate_model(teacher, test_ds, label=f"{args.teacher_arch} Teacher (Reused)")
        else:
            teacher, teacher_base = build_teacher_model(
                arch=args.teacher_arch,
                img_size=args.img_size,
                num_classes=NUM_CLASSES,
                dropout_rate=dropout_rate,
            )
            teacher = train_standalone_model(
                model=teacher,
                base_model=teacher_base,
                train_ds=train_ds,
                val_ds=val_ds,
                warmup_epochs=args.warmup_epochs,
                finetune_epochs=args.finetune_epochs,
                steps_per_epoch=steps_per_epoch,
                label=f"{args.teacher_arch} Teacher ({args.color_mode}, {args.version_tag})",
                ce_loss=supervised_ce_loss,
                unfreeze_layers=teacher_unfreeze_layers,
                unfreeze_ratio=teacher_unfreeze_ratio,
                freeze_bn=True,
                mixup_alpha=args.mixup_alpha,
                weight_decay=args.weight_decay,
            )
            teacher_metrics = evaluate_model(teacher, test_ds, label=f"{args.teacher_arch} Teacher")
            teacher.save(teacher_path)
            print(f"Saved teacher model to {teacher_path}")

            log_results(
                results_csv,
                make_result_row(
                    args=args,
                    model_type=f"{args.teacher_arch}_teacher",
                    teacher_arch=args.teacher_arch,
                    metrics=teacher_metrics,
                    model_path=str(teacher_path.as_posix()),
                ),
            )
        distill_teacher = teacher

    # 2. Train MobileNetV2 Student with Knowledge Distillation
    student, student_base = build_student_mobilenetv2(
        img_size=args.img_size,
        num_classes=NUM_CLASSES,
        dropout_rate=dropout_rate,
    )
    student = train_distilled_student(
        student=student,
        student_base=student_base,
        teacher=distill_teacher,
        train_ds=train_ds,
        val_ds=val_ds,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        temp=args.temp,
        alpha=args.alpha,
        steps_per_epoch=steps_per_epoch,
        student_loss_fn=supervised_ce_loss,
        unfreeze_layers=student_unfreeze_layers,
        freeze_bn=True,
        mixup_alpha=args.mixup_alpha,
        weight_decay=args.weight_decay,
    )
    student_metrics = evaluate_model(student, test_ds, label="MobileNetV2 Student KD")
    student_path = (
        out_dir / f"mobilenetv2_kd_{args.color_mode}_T{args.temp}_a{args.alpha}{tag_suffix}.keras"
    )
    student_to_save = export_clean_float32_student(
        student,
        img_size=args.img_size,
        num_classes=NUM_CLASSES,
        dropout_rate=dropout_rate,
    )
    student_to_save.save(student_path)
    print(f"Saved distilled student model to {student_path}")

    log_results(
        results_csv,
        make_result_row(
            args=args,
            model_type="mobilenetv2_kd",
            teacher_arch=args.teacher_arch,
            metrics=student_metrics,
            model_path=str(student_path.as_posix()),
            temp=args.temp,
            alpha=args.alpha,
        ),
    )


if __name__ == "__main__":
    main()
