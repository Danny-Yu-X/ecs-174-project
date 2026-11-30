# Fine-Grained Commercial & Military Aircraft Classification (183 Classes)

**ECS 174 — Computer Vision Final Project**

A multi-model computer vision pipeline designed to classify **183 fine-grained commercial and military aircraft variants** by merging **FGVC-Aircraft** and **AeroScan Military** into a unified, leak-free classification benchmark. We evaluate convolutional, detection-backbone, transformer, and two-stage detector-to-classifier architectures—**ConvNeXt-Small (CNN)**, **YOLOv11m-cls**, **ViT-B/16**, and a **Two-Stage Frozen YOLOv11m Detector $\rightarrow$ ViT-B/16** pipeline—on the held-out test set (`5,694` images) across Top-1/Top-5 accuracy, Macro F1, ROC-AUC, and Precision-Recall curves.

---

## 1. Benchmark Results (Held-Out Test Split — 5,694 Images)

| Model Architecture | Paradigm | Test Top-1 Acc | Test Top-5 Acc | Macro F1 | Micro ROC-AUC | Macro ROC-AUC | Micro PR-AUC | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN (ConvNeXt-Small)** | Single-Stage Pure CNN | **75.45%** | 91.59% | **0.7532** | 0.9817 | 0.9804 | 0.7896 | 0.7948 |
| **YOLOv11m-cls** | Single-Stage Detection Backbone | 75.17% | **91.92%** | 0.7512 | **0.9956** | **0.9954** | **0.8328** | **0.8182** |
| **ViT-B/16** | Single-Stage Vision Transformer | 64.77% | 84.83% | 0.6497 | 0.9775 | 0.9760 | 0.6989 | 0.7008 |
| **Frozen YOLOv11m Crop $\rightarrow$ ViT-B/16** | Two-Stage Detector + Classifier | 38.04% | 54.43% | 0.3607 | 0.8831 | 0.8917 | 0.3828 | 0.4352 |

*Bold values indicate the best result per metric.*

### Test ROC & Precision-Recall Comparison
![Test ROC and Precision-Recall Curves](runs/eval/roc_pr_curves.png)

### Two-Stage Frozen Detector $\rightarrow$ ViT Ablation Curves
![Two-Stage YOLO to ViT ROC and PR Curves](runs/eval/two_stage_yolo_vit_curves.png)

### Key Findings & Error Analysis
1. **Convolutional Inductive Bias Wins on Fine-Grained Aircraft:** **ConvNeXt-Small** achieves the highest Test Top-1 accuracy (**75.45%**) and Macro F1 (**0.7532**), while **YOLOv11m-cls** achieves the highest Top-5 accuracy (**91.92%**), Micro/Macro ROC-AUC (**0.9956** / **0.9954**), and Micro/Macro PR-AUC (**0.8328** / **0.8182**). Both convolutional backbones outperform **ViT-B/16** (**64.77%** Top-1) by over 10 percentage points, confirming that hierarchical local filters capture subtle airframe cues (engine count, winglet shape, tailplane geometry) more sample-efficiently than patch-based self-attention at ~120 training images per class.
2. **Why the Two-Stage Frozen YOLO $\rightarrow$ ViT Pipeline Dropped to 38.04%:** Chaining a frozen COCO-pretrained detector (`yolo11m.pt`, COCO class `4` `airplane`) ahead of `ViT-B/16` achieved an **86.20%** aircraft detection rate but reduced Top-1 accuracy by 26.7 percentage points (`64.77%` $\rightarrow$ `38.04%`) due to:
   * **Train/Test Crop Distribution Shift:** `ViT-B/16` was trained on uncropped FGVC images and ground-truth-padded AeroScan crops; tight detector bounding boxes at test time altered aspect ratios and clipped discriminative wingtips/tailplanes.
   * **COCO Domain Gap on Military Platforms:** A generic `airplane` detector under-detects or mis-crops military helicopters (`AH-64`, `UH-60`, `CH-47`), UAVs (`MQ-9`, `RQ-4`), and stealth silhouettes.

---

## 2. Dataset Construction & Taxonomy (`183 Classes`)

We combine two complementary benchmarks totaling **33,541 aircraft images** across `train` (**22,168** / `66.1%`), `val` (**5,679** / `16.9%`), and `test` (**5,694** / `17.0%`) splits, preserving each source dataset's native partition boundaries to prevent cross-split leakage:

| Source Dataset | Domain | Original Classes | Images Used | Preprocessing Applied |
| :--- | :--- | :---: | :---: | :--- |
| **FGVC-Aircraft** (`seryouxblaster764/fgvc-aircraft`) | Commercial & Civil Variants | 100 | 10,000 | Official `train`/`val`/`test` CSV splits (3,334 / 3,333 / 3,333); sanitized folder names |
| **AeroScan Military** (`ahnuf05/aeroscan-military-aircraft-classification`) | Military Fighters, Bombers, UAVs & Helicopters | 88 | 23,541 | Filtered out `bg_birds_*` / `bg_drones_*` negatives; mapped IDs `0–87`; cropped largest ground-truth YOLO bounding box (+5% margin) |
| **Merged Unified Dataset** | **Combined Commercial + Military** | **183** | **33,541** | Deduplicated overlapping models strictly within each split |

### Overlap Resolution & Deduplication
Five aircraft types appeared in both FGVC-Aircraft and AeroScan under different naming conventions. Overlapping classes were merged into standardized folder names within each split (`train`, `val`, `test`):

- `C130` (AeroScan) $\rightarrow$ **`C-130`** (FGVC)
- `EF2000` (AeroScan) $\rightarrow$ **`Eurofighter_Typhoon`** (FGVC)
- `F16` (AeroScan) $\rightarrow$ **`F-16A_B`** (FGVC)
- `F18` (AeroScan) $\rightarrow$ **`F_A-18`** (FGVC)
- `Tornado` (AeroScan) $\rightarrow$ **`Tornado`** (FGVC — exact match)

---

## 3. Repository Structure

```text
ecs-174-project/
├── Data/                                     # Ignored by Git (generated locally via prepare_data.py)
│   └── merged_aircraft/
│       ├── train/                            # 22,168 images across 183 class folders
│       ├── val/                              # 5,679 images across 183 class folders
│       └── test/                             # 5,694 images across 183 class folders
├── scripts/
│   ├── prepare_data.py                       # Downloads datasets via kagglehub, crops AeroScan boxes, builds train/val/test
│   ├── rename_mil_classes.py                 # Maps AeroScan integer IDs (00–87) to real aircraft model names
│   ├── merge_overlaps.py                     # Merges overlapping military classes into FGVC hyphenated naming convention
│   ├── train_yolo.py                         # Trains YOLOv11m-cls (50 epochs, AdamW + Cosine LR)
│   ├── train_vit.py                          # Fine-tunes ViT-B/16 (30 epochs, bf16 AMP, warmup + Cosine LR)
│   ├── train_cnn.py                          # Fine-tunes ConvNeXt-Small (30 epochs, bf16 AMP, warmup + Cosine LR)
│   ├── evaluate_models.py                    # Evaluates all 3 single-stage models on test/ and plots ROC/PR curves
│   └── eval_yolo_vit_pipeline.py             # Evaluates two-stage frozen YOLOv11m detector -> ViT-B/16 pipeline
├── runs/
│   ├── classify/runs/yolo_cls/aircraft_183_v1/
│   ├── vit_cls/aircraft_183_v1/              # history.json & class_names.json (*.pth excluded from Git)
│   ├── cnn_cls/aircraft_183_v1/              # history.json & class_names.json (*.pth excluded from Git)
│   └── eval/
│       ├── roc_pr_curves.png                 # Multi-model ROC & Precision-Recall comparison plot
│       ├── two_stage_yolo_vit_curves.png     # Two-stage frozen YOLO -> ViT ablation ROC & PR curves
│       ├── test_metrics_summary.json         # Exact test metrics across all 4 experiments
│       └── per_class_f1.csv                  # Per-class F1 scores across all 183 aircraft classes
├── .gitignore
└── README.md