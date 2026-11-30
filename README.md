# Fine-Grained Commercial & Military Aircraft Classification (183 Classes)

**ECS 174 — Computer Vision Final Project**

A multi-model computer vision pipeline designed to classify **183 fine-grained commercial and military aircraft variants** by merging **FGVC-Aircraft** and **AeroScan Military** into a unified, leak-free classification benchmark. We evaluate and compare modern convolutional, detection-backbone, and transformer architectures—**CNN**, **YOLOv11m-cls**, and **Vision Transformer (ViT)**—across Top-1/Top-5 accuracy, macro F1, and per-class ROC/Precision-Recall curves.

---

## 1. Dataset Construction & Taxonomy (`183 Classes`)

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

## 2. Repository Structure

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
│   └── train_yolo.py                         # Trains YOLOv11m-cls, evaluates test split, and exports class_names.json
├── runs/
│   └── classify/
│       └── runs/
│           └── yolo_cls/
│               └── aircraft_183_v1/
│                   ├── weights/
│                   │   └── best.pt           # Best validation checkpoint (21.3 MB)
│                   ├── results.csv           # Epoch-by-epoch loss & Top-1/Top-5 accuracy logs
│                   ├── confusion_matrix.png  # Normalized 183-class confusion matrix
│                   └── class_names.json      # Index-to-aircraft-name mapping (0–182)
├── .gitignore
└── README.md