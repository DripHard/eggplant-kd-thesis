# Eggplant Foliar Disease Classification via Knowledge Distillation & Edge Quantization

End-to-end computer vision pipeline for offline eggplant (*Solanum melongena*) foliar disease classification on low-cost Android devices using ResNet-50 → MobileNetV2 response-based Knowledge Distillation and TensorFlow Lite (LiteRT) INT8 quantization.

---

## 1. Dataset & Leakage-Free Preprocessing
- **Source Dataset:** SLIF-Brinjal (`data/Raw_Dataset/`)
- **Retained Classes (7):** `Healthy` (129), `Cercospora_Leaf_Spot` (378), `Bacterial_Leaf_Spot` (132), `Bacterial_Blight` (174), `Powdery_Mildew` (148), `Mosaic_Virus` (270), `Little_Leaf` (107). *(Excluded: `Bacterial_Wilt`)*
- **Total Retained Images:** 1,338
- **Data Cleaning:** Recursively removed macOS `.DS_Store` artifacts; verified valid image extensions only.
- **Splitting Strategy (`01_preprocessing/prepare_splits.py`):** Root-ID stratified group split (70% / 15% / 15%) to guarantee zero augmented/duplicate image leakage across splits:
  - **Train:** 938 images (70.1%)
  - **Validation:** 201 images (15.0%)
  - **Test:** 199 images (14.9%)
  - Saved to `01_preprocessing/splits.csv` (converted Windows `\` paths to POSIX `/` for Linux/Colab compatibility).

## 2. Color-Space Ablation Module (`01_preprocessing/color_spaces.py`)
All images are resized to `224×224` (`cv2.INTER_AREA`) and transformed into 3-channel `uint8` arrays across 6 candidate color spaces:
1. `rgb` — Standard RGB
2. `gray` — Grayscale replicated to 3 channels
3. `hsv` — Hue, Saturation, Value
4. `lab` — CIELAB
5. `lab_a` — CIELAB `a*` (green–magenta chrominance) replicated to 3 channels
6. `exg_exr` — Normalized Excess Green minus Excess Red `(2g - r - b) - (1.4r - g)` replicated to 3 channels

## 3. Training & Knowledge Distillation (`02_training_kd/train_kd.py`)
- **Environment:** Google Colab (NVIDIA L4 GPU, 24 GB VRAM)
- **Teacher:** ImageNet-pretrained ResNet-50 (`GlobalAveragePooling2D` + `Dropout(0.5)` + 7-class logits head)
- **Student:** ImageNet-pretrained MobileNetV2 (`alpha=1.0`, same head)
- **Distillation Loss:** Response-based KD combining KL-Divergence and Cross-Entropy:
  $$\mathcal{L} = \alpha \cdot T^2 \cdot \text{KL}\left(\sigma(z_t/T) \,\|\, \sigma(z_s/T)\right) + (1 - \alpha) \cdot \text{CE}(y, z_s)$$
  *(Default hyperparameters: $T = 4.0$, $\alpha = 0.5$)*
- **Training Schedule (2-Stage):**
  1. **Warm-up (8 epochs):** Frozen backbone, `Adam(1e-3)`
  2. **Fine-tuning (20 epochs):** Selective unfreezing (top 30 layers for ResNet-50; top 40 layers for MobileNetV2) with `CosineDecay` from `1e-4`.
- **Augmentations (Train only):** Random horizontal/vertical flips, rotation (`0.2`), zoom (`0.1`), brightness (`0.15`), contrast (`0.15`).

## 4. TFLite Export & Quantization (`03_tflite_export/export_tflite.py`)
- Exports both **Float32** and **Full-Integer INT8** `.tflite` models from the winning distilled student checkpoint.
- INT8 calibration uses a representative dataset generator (150–200 images sampled from the `train` split).
- Evaluates both `.tflite` models on the `test` split via `tf.lite.Interpreter` to verify Accuracy/Macro-F1 parity and measure model size reduction (MB).

## 5. Experiment Log & Results
| Phase | Status | Notes / Output |
| :--- | :--- | :--- |
| Repo & `.gitignore` setup | Completed | Pushed to `DripHard/eggplant-kd-thesis` (`master`) |
| Leakage-free split (`splits.csv`) | Completed | 938 / 201 / 199 (1,338 total) |
| Color-space module sanity check | Completed | All 6 modes verified `(224, 224, 3)` `uint8` |
| 6-Color-Space KD Ablation (Colab L4) | In Progress | Backed up to Drive `outputs/results.csv` |
| TFLite Float32 vs. INT8 Export | Pending | Run on winning color-space checkpoint |
| Android App Integration (`04_android_app`) | Pending | Kotlin + LiteRT offline inference |
