"""Error analysis for v1 TFLite models (Float32 & INT8) on the 199-image test split."""

import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
PREPROC_DIR = REPO_ROOT / "01_preprocessing"
if str(PREPROC_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROC_DIR))

from color_spaces import transform_color_space  # noqa: E402

IMG_SIZE = 224
SPLITS_CSV = REPO_ROOT / "01_preprocessing" / "splits.csv"
LABELS_TXT = REPO_ROOT / "04_android_app" / "app" / "src" / "main" / "assets" / "labels.txt"
OUT_DIR = REPO_ROOT / "02_training_kd" / "error_analysis_v1"

MODEL_FILENAMES = {
    "float32": "mobilenetv2_kd_rgb_T4.0_a0.5_float32.tflite",
    "int8": "mobilenetv2_kd_rgb_T4.0_a0.5_int8.tflite",
}

MODEL_SEARCH_DIRS = [
    REPO_ROOT / "03_tflite_export",
    REPO_ROOT / "03_export_tflite",
    REPO_ROOT / "04_android_app" / "app" / "src" / "main" / "assets",
]


def load_labels(labels_path: Path) -> List[str]:
    if not labels_path.exists():
        raise FileNotFoundError(f"labels.txt not found at {labels_path}")
    labels = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError(f"No labels found in {labels_path}")
    return labels


def locate_model(filename: str) -> Path:
    for search_dir in MODEL_SEARCH_DIRS:
        candidate = search_dir / filename
        if candidate.exists():
            return candidate
    searched = ", ".join(str(d) for d in MODEL_SEARCH_DIRS)
    raise FileNotFoundError(f"Could not locate {filename}. Searched: {searched}")


def resolve_filepath(filepath: str) -> str:
    p = Path(filepath)
    if p.exists():
        return str(p)
    alt = REPO_ROOT / filepath
    if alt.exists():
        return str(alt)
    return str(p)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits)
    exps = np.exp(shifted)
    denom = np.sum(exps)
    if denom <= 0.0:
        return np.zeros_like(logits, dtype=np.float32)
    return (exps / denom).astype(np.float32)


def run_tflite_inference(
    model_path: Path,
    images_rgb_f32: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Run TFLite inference over preprocessed RGB float32 [0..255] images.

    Returns:
        (pred_indices, pred_confidences) each of shape (N,).
    """
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_index = input_details["index"]
    out_index = output_details["index"]
    in_dtype = input_details["dtype"]
    out_dtype = output_details["dtype"]
    in_scale, in_zero = input_details["quantization"]
    out_scale, out_zero = output_details["quantization"]

    preds: List[int] = []
    confs: List[float] = []

    for img in images_rgb_f32:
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

        probs = softmax(logits)
        pred_idx = int(np.argmax(probs))
        preds.append(pred_idx)
        confs.append(float(probs[pred_idx]))

    return np.array(preds, dtype=np.int32), np.array(confs, dtype=np.float32)


def save_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title(title, fontsize=13, pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def report_model_metrics(
    tag: str,
    model_path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    heatmap_path: Path,
) -> None:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    num_correct = int(np.sum(y_true == y_pred))

    print("=" * 80)
    print(f"MODEL: {tag.upper()} ({model_path.name})")
    print(f"Path : {model_path}")
    print(f"Overall Accuracy : {acc:.4f} ({num_correct}/{len(y_true)})")
    print(f"Macro F1-Score   : {macro_f1:.4f}")
    print("-" * 80)
    print("Classification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print("Raw Confusion Matrix (rows = True, cols = Pred):")
    print(cm_df.to_string())

    # Top 10 most frequent misclassified pairs
    pair_counts: Counter = Counter()
    for t_idx, p_idx in zip(y_true, y_pred):
        if t_idx != p_idx:
            pair_counts[(class_names[t_idx], class_names[p_idx])] += 1

    print("\nTop 10 Most Frequent Misclassified Pairs (True -> Pred: count):")
    for rank, ((t_lbl, p_lbl), count) in enumerate(pair_counts.most_common(10), start=1):
        print(f"  {rank:2d}. {t_lbl} -> {p_lbl}: {count}")

    save_confusion_matrix_heatmap(
        cm=cm,
        class_names=class_names,
        title=f"v1 Confusion Matrix — {tag.upper()} (Acc={acc:.2%}, Macro F1={macro_f1:.4f})",
        out_path=heatmap_path,
    )
    print(f"\nSaved confusion matrix heatmap to: {heatmap_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    class_names = load_labels(LABELS_TXT)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    df = pd.read_csv(SPLITS_CSV)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    df_test["resolved_path"] = df_test["filepath"].apply(resolve_filepath)
    df_test["label_idx"] = df_test["label"].map(class_to_idx).astype(np.int32)

    print(f"Loaded {len(df_test)} test images from {SPLITS_CSV}")
    print(f"Classes ({len(class_names)}): {class_names}")

    # Preprocess all test images once (RGB 224x224 float32 in [0..255])
    images_rgb_f32: List[np.ndarray] = []
    for path_str in df_test["resolved_path"]:
        img_bgr = cv2.imread(path_str)
        if img_bgr is None:
            raise ValueError(f"Failed to read test image: {path_str}")
        rgb = transform_color_space(img_bgr, mode="rgb", size=IMG_SIZE)
        images_rgb_f32.append(rgb.astype(np.float32))

    y_true = df_test["label_idx"].to_numpy(dtype=np.int32)

    results: Dict[str, Tuple[np.ndarray, np.ndarray, Path]] = {}
    for tag, filename in MODEL_FILENAMES.items():
        model_path = locate_model(filename)
        y_pred, y_conf = run_tflite_inference(model_path, images_rgb_f32)
        results[tag] = (y_pred, y_conf, model_path)
        heatmap_path = OUT_DIR / f"cm_v1_{tag}.png"
        report_model_metrics(tag, model_path, y_true, y_pred, class_names, heatmap_path)

    # Compare Float32 vs INT8 quantization regressions
    fp32_pred, fp32_conf, _ = results["float32"]
    int8_pred, int8_conf, _ = results["int8"]

    fp32_right = fp32_pred == y_true
    int8_right = int8_pred == y_true

    regressions_mask = fp32_right & (~int8_right)
    improvements_mask = (~fp32_right) & int8_right
    disagreements = int(np.sum(fp32_pred != int8_pred))

    print("\n" + "=" * 80)
    print("FLOAT32 vs. INT8 QUANTIZATION COMPARISON")
    print("=" * 80)
    print(f"Total prediction disagreements (FP32 != INT8): {disagreements}/{len(y_true)}")
    print(f"Quantization regressions (FP32 right, INT8 wrong): {int(np.sum(regressions_mask))}")
    print(f"Quantization gains       (FP32 wrong, INT8 right): {int(np.sum(improvements_mask))}")

    reg_by_class: Counter = Counter()
    reg_details: List[str] = []
    for idx in np.where(regressions_mask)[0]:
        t_lbl = class_names[y_true[idx]]
        p_int8 = class_names[int8_pred[idx]]
        reg_by_class[t_lbl] += 1
        reg_details.append(
            f"  - {df_test.loc[idx, 'filepath']} | True={t_lbl} | "
            f"FP32={t_lbl} ({fp32_conf[idx]:.3f}) -> INT8={p_int8} ({int8_conf[idx]:.3f})"
        )

    print("\nQuantization Regressions Grouped by True Class:")
    if reg_by_class:
        for cls_name in class_names:
            if reg_by_class[cls_name] > 0:
                print(f"  {cls_name}: {reg_by_class[cls_name]}")
        print("\nRegression Details:")
        for line in reg_details:
            print(line)
    else:
        print("  None (0 regressions).")

    # Save CSV of all misclassified test images (by either Float32 or INT8)
    mis_rows = []
    for idx in range(len(df_test)):
        if (fp32_pred[idx] != y_true[idx]) or (int8_pred[idx] != y_true[idx]):
            mis_rows.append(
                {
                    "filepath": df_test.loc[idx, "filepath"],
                    "true_label": class_names[y_true[idx]],
                    "fp32_pred": class_names[fp32_pred[idx]],
                    "fp32_conf": round(float(fp32_conf[idx]), 6),
                    "int8_pred": class_names[int8_pred[idx]],
                    "int8_conf": round(float(int8_conf[idx]), 6),
                }
            )

    mis_csv_path = OUT_DIR / "misclassified_v1.csv"
    pd.DataFrame(mis_rows).to_csv(mis_csv_path, index=False)
    print(f"\nSaved {len(mis_rows)} misclassified test image records to: {mis_csv_path}")


if __name__ == "__main__":
    main()
