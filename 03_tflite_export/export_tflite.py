"""Export a trained Keras model to Float32 and full-integer INT8 TFLite models
and verify quantization parity on the test split.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf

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


def resolve_filepath(filepath: str) -> str:
    path = Path(filepath)
    if path.exists():
        return str(path)
    alt = REPO_ROOT / filepath
    if alt.exists():
        return str(alt)
    return str(path)


def load_image_float32(filepath: str, color_mode: str) -> np.ndarray:
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        raise ValueError(f"Failed to read image: {filepath}")
    transformed = transform_color_space(img_bgr, mode=color_mode, size=IMG_SIZE)
    return transformed.astype(np.float32)


def sample_calibration_paths(
    df_train: pd.DataFrame,
    num_samples: int = 180,
    seed: int = 42,
) -> List[str]:
    """Sample 150-200 representative training images stratified across classes."""
    n = min(len(df_train), num_samples)
    rng = np.random.default_rng(seed)
    classes = sorted(df_train["label"].unique())
    per_class = max(1, n // len(classes))

    selected_indices: List[int] = []
    for cls in classes:
        cls_indices = df_train.index[df_train["label"] == cls].to_numpy()
        take = min(len(cls_indices), per_class)
        chosen = rng.choice(cls_indices, size=take, replace=False)
        selected_indices.extend(chosen.tolist())

    # Top up remaining slots randomly without replacement to reach exact n
    if len(selected_indices) < n:
        remaining = np.setdiff1d(df_train.index.to_numpy(), np.array(selected_indices))
        extra = rng.choice(remaining, size=n - len(selected_indices), replace=False)
        selected_indices.extend(extra.tolist())

    rng.shuffle(selected_indices)
    return df_train.loc[selected_indices, "filepath"].tolist()


def export_float32_tflite(model: tf.keras.Model, out_path: Path) -> Path:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    return out_path


def export_int8_tflite(
    model: tf.keras.Model,
    calib_paths: List[str],
    color_mode: str,
    out_path: Path,
) -> Path:
    def representative_dataset_gen() -> Iterator[List[np.ndarray]]:
        for path in calib_paths:
            img = load_image_float32(path, color_mode)
            yield [np.expand_dims(img, axis=0)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    return out_path


def evaluate_tflite_model(
    tflite_path: Path,
    df_test: pd.DataFrame,
    color_mode: str,
) -> Dict[str, float]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_index = input_details["index"]
    out_index = output_details["index"]
    in_dtype = input_details["dtype"]
    out_dtype = output_details["dtype"]
    in_scale, in_zero = input_details["quantization"]
    out_scale, out_zero = output_details["quantization"]

    y_true: List[int] = []
    y_pred: List[int] = []

    for _, row in df_test.iterrows():
        img = load_image_float32(row["filepath"], color_mode)
        inp = np.expand_dims(img, axis=0)

        if in_dtype in (np.int8, np.uint8) and in_scale > 0:
            info = np.iinfo(in_dtype)
            inp = np.clip(np.round(inp / in_scale + in_zero), info.min, info.max).astype(in_dtype)
        else:
            inp = inp.astype(in_dtype)

        interpreter.set_tensor(in_index, inp)
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_index)[0]

        if out_dtype in (np.int8, np.uint8) and out_scale > 0:
            logits = (raw_out.astype(np.float32) - out_zero) * out_scale
        else:
            logits = raw_out.astype(np.float32)

        y_true.append(int(row["label_idx"]))
        y_pred.append(int(np.argmax(logits)))

    size_mb = tflite_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "size_mb": float(size_mb),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained .keras model to Float32 and full-integer INT8 TFLite."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained .keras model.",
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
        help="Color space transformation mode matching the trained model.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="03_tflite_export",
        help="Directory to write exported .tflite files.",
    )
    parser.add_argument(
        "--num_calib",
        type=int,
        default=180,
        help="Number of training images for INT8 calibration (recommended: 150-200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for calibration sampling (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["filepath"] = df["filepath"].apply(resolve_filepath)
    df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(np.int32)

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print(f"Loading Keras model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)

    stem = model_path.stem
    fp32_path = out_dir / f"{stem}_float32.tflite"
    int8_path = out_dir / f"{stem}_int8.tflite"

    print(f"Exporting Float32 TFLite -> {fp32_path}")
    export_float32_tflite(model, fp32_path)

    calib_paths = sample_calibration_paths(df_train, num_samples=args.num_calib, seed=args.seed)
    print(f"Exporting INT8 TFLite ({len(calib_paths)} calibration images) -> {int8_path}")
    export_int8_tflite(model, calib_paths, args.color_mode, int8_path)

    print(f"\nEvaluating exported TFLite models on test split ({len(df_test)} images)...")
    fp32_metrics = evaluate_tflite_model(fp32_path, df_test, args.color_mode)
    int8_metrics = evaluate_tflite_model(int8_path, df_test, args.color_mode)

    print("\n=== TFLite Quantization Parity Summary ===")
    print(
        f"Float32 ({fp32_path.name}): "
        f"Accuracy = {fp32_metrics['accuracy']:.4f} | "
        f"Macro F1 = {fp32_metrics['macro_f1']:.4f} | "
        f"Size = {fp32_metrics['size_mb']:.2f} MB"
    )
    print(
        f"INT8    ({int8_path.name}): "
        f"Accuracy = {int8_metrics['accuracy']:.4f} | "
        f"Macro F1 = {int8_metrics['macro_f1']:.4f} | "
        f"Size = {int8_metrics['size_mb']:.2f} MB"
    )
    acc_drop = fp32_metrics["accuracy"] - int8_metrics["accuracy"]
    f1_drop = fp32_metrics["macro_f1"] - int8_metrics["macro_f1"]
    compression = (
        fp32_metrics["size_mb"] / int8_metrics["size_mb"]
        if int8_metrics["size_mb"] > 0
        else 0.0
    )
    print(
        f"Delta (FP32 - INT8): Acc = {acc_drop:+.4f} | Macro F1 = {f1_drop:+.4f} | "
        f"Size Reduction = {compression:.2f}x"
    )


if __name__ == "__main__":
    main()
