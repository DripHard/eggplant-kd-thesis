"""Color space transformation module for SLIF-Brinjal ablation experiments."""

from typing import Tuple

import cv2
import numpy as np

SUPPORTED_COLOR_MODES: Tuple[str, ...] = (
    "rgb",
    "gray",
    "hsv",
    "lab",
    "lab_a",
    "exg_exr",
)


def transform_color_space(
    img_bgr: np.ndarray,
    mode: str = "rgb",
    size: int = 224,
) -> np.ndarray:
    """Resize a BGR image with INTER_AREA and transform it into the requested color space.

    Args:
        img_bgr: Input image in OpenCV BGR uint8 format with shape (H, W, 3).
        mode: Target color space mode. One of:
            - "rgb": BGR to RGB.
            - "gray": Grayscale replicated across 3 channels.
            - "hsv": BGR to HSV.
            - "lab": BGR to CIELAB.
            - "lab_a": CIELAB a* channel replicated across 3 channels.
            - "exg_exr": Normalized Excess Green minus Excess Red
              ((2g - r - b) - (1.4r - g)), min-max scaled to [0, 255] uint8
              and replicated across 3 channels.
        size: Output spatial dimension (size x size). Defaults to 224.

    Returns:
        Transformed image as a uint8 NumPy array of shape (size, size, 3).
    """
    if img_bgr is None or not isinstance(img_bgr, np.ndarray):
        raise ValueError("img_bgr must be a valid non-empty NumPy array.")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {img_bgr.shape}.")

    mode_key = mode.lower().strip()
    if mode_key not in SUPPORTED_COLOR_MODES:
        raise ValueError(
            f"Unsupported color mode '{mode}'. Supported modes: {SUPPORTED_COLOR_MODES}"
        )

    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)

    if mode_key == "rgb":
        out = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    elif mode_key == "gray":
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        out = np.stack([gray, gray, gray], axis=-1)
    elif mode_key == "hsv":
        out = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    elif mode_key == "lab":
        out = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    elif mode_key == "lab_a":
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        a_ch = lab[:, :, 1]
        out = np.stack([a_ch, a_ch, a_ch], axis=-1)
    elif mode_key == "exg_exr":
        rgb_f = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        r_raw = rgb_f[:, :, 0]
        g_raw = rgb_f[:, :, 1]
        b_raw = rgb_f[:, :, 2]

        denom = r_raw + g_raw + b_raw + 1e-6
        r = r_raw / denom
        g = g_raw / denom
        b = b_raw / denom

        exg = 2.0 * g - r - b
        exr = 1.4 * r - g
        index = exg - exr

        min_val = float(np.min(index))
        max_val = float(np.max(index))
        if max_val - min_val > 1e-8:
            scaled = (index - min_val) / (max_val - min_val) * 255.0
        else:
            scaled = np.zeros_like(index, dtype=np.float32)

        ch = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        out = np.stack([ch, ch, ch], axis=-1)

    return np.ascontiguousarray(out, dtype=np.uint8)
