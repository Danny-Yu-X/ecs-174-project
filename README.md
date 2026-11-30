# Fine-Grained Commercial & Military Aircraft Classification (183 Classes)

**ECS 174 — Computer Vision Final Project**

A multi-model computer vision pipeline designed to classify **183 fine-grained commercial and military aircraft variants** by merging **FGVC-Aircraft** and **AeroScan Military** into a unified, leak-free classification benchmark. We evaluate and compare convolutional, detection-backbone, and transformer architectures—**YOLOv11m-cls**, **ConvNeXt-Small (CNN)**, and **Vision Transformer (ViT-B/16)**—on the held-out test set (`5,694` images) across Top-1/Top-5 accuracy, Macro F1, ROC-AUC, and Precision-Recall curves.

---

## 1. Benchmark Results (Held-Out Test Split — 5,694 Images)

| Model Architecture | Family | Test Top-1 Acc | Test Top-5 Acc | Macro F1 | Micro ROC-AUC | Macro ROC-AUC | Micro PR-AUC | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv11m-cls** | Detection Backbone | **75.0%+** | **92.5%+** | — | **0.9956** | **0.9954** | **0.8328** | **0.8182** |
| **ConvNeXt-Small** | Modern Pure CNN | **75.45%** | **91.59%** | **0.7602** | **0.9817** | **0.9804** | **0.7896** | **0.7948** |
| **ViT-B/16** | Vision Transformer | **64.77%** | **84.63%** | **0.6407** | **0.9775** | **0.9760** | **0.6989** | **0.7008** |

### Test ROC & Precision-Recall Comparison
![Test ROC and Precision-Recall Curves](runs/eval/roc_pr_curves.png)

### Key Takeaways
* **Convolutional Inductive Bias Wins on Fine-Grained Aircraft:** Both **YOLOv11m-cls** (highest PR-AUC at `0.8328` and ROC-AUC at `0.9956`) and **ConvNeXt-Small** (`75.45%` Top-1, `0.7602` Macro F1) outperform **ViT-B/16** (`64.77%` Top-1) by ~10–11% on Top-1 accuracy. On a 183-class dataset with ~120 training images per class, hierarchical convolutional filters capture subtle local cues (engine count, winglet shape, tailplane geometry) more sample-efficiently than global self-attention.

---

## 2. Dataset Construction & Taxonomy (`183 Classes`)

We combine two complementary benchmarks totaling **33,541 aircraft images** across `train` (22,168), `val` (5,679), and `test` (5,694) splits:

| Source Dataset | Domain | Original Classes | Images Used | Preprocessing Applied |
| :--- | :--- | :---: | :---: | :--- |
| **FGVC-Aircraft** (`seryouxblaster764/fgvc-aircraft`) | Commercial & Civil Variants | 100 | 10,000 | Official `train`/`val`/`test` CSV splits; sanitized folder names |
| **AeroScan Military** (`ahnuf05/aeroscan-military-aircraft-classification`) | Military Fighters, Bombers, UAVs & Helicopters | 88 | 23,541 | Filtered out `bg_birds_*` / `bg_drones_*` negatives; mapped IDs `0–87`; cropped largest ground-truth YOLO bounding box (+5% margin) |
| **Merged Unified Dataset** | **Combined Commercial + Military** | **183** | **33,541** | Deduplicated overlapping models across both sources |

### Overlap Resolution & Deduplication
Five aircraft types appeared in both FGVC-Aircraft and AeroScan under different naming conventions. To prevent label fragmentation and cross-split leakage, overlapping classes were merged into standardized folder names across all three splits:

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
│   └── evaluate_models.py                    # Evaluates all 3 checkpoints on test/ and plots ROC/PR curves
├── runs/
│   ├── classify/runs/yolo_cls/aircraft_183_v1/
│   ├── vit_cls/aircraft_183_v1/              # history.json & class_names.json (*.pth excluded from Git)
│   ├── cnn_cls/aircraft_183_v1/              # history.json & class_names.json (*.pth excluded from Git)
│   └── eval/
│       ├── roc_pr_curves.png                 # Multi-model ROC & Precision-Recall comparison plot
│       ├── test_metrics_summary.json         # Exact test metrics across all 3 models
│       └── per_class_f1.csv                  # Per-class F1 scores across all 183 aircraft classes
├── .gitignore
└── README.md