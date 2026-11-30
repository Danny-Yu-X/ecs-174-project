import re
import shutil
import cv2
import pandas as pd
import kagglehub
from pathlib import Path

OUTPUT_DIR = Path("Data/merged_aircraft")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CROP_AEROSCAN_BOXES = True  # Set False if you prefer uncropped 640x640 full images


def clean_class_name(name: str) -> str:
    """Replace slashes and invalid Windows filename chars with underscores."""
    name = str(name).strip()
    name = re.sub(r'[\\/:*?"<>|\s]+', "_", name)
    return name.strip("_")


def find_image_lookup(root_dir: Path) -> dict[str, Path]:
    """Map image filename/stem to its full path anywhere inside root_dir."""
    lookup = {}
    for p in root_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            lookup[p.name] = p
            lookup[p.stem] = p
    return lookup


def copy_image(src: Path, split: str, class_name: str, prefix: str):
    dest_dir = OUTPUT_DIR / split / clean_class_name(class_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / f"{prefix}_{src.name}"
    if not dest_file.exists():
        shutil.copy2(src, dest_file)


def process_fgvc(fgvc_root: Path):
    print("Indexing FGVC-Aircraft images...")
    img_lookup = find_image_lookup(fgvc_root)

    split_map = {"train": "train", "val": "val", "test": "test"}
    copied = 0

    for csv_name, target_split in split_map.items():
        csv_matches = list(fgvc_root.rglob(f"{csv_name}.csv"))
        if not csv_matches:
            raise FileNotFoundError(f"Could not find {csv_name}.csv in {fgvc_root}")

        df = pd.read_csv(csv_matches[0])
        cols_lower = {c.lower(): c for c in df.columns}
        file_col = cols_lower.get("filename") or cols_lower.get("image") or df.columns[0]
        label_col = cols_lower.get("classes") or cols_lower.get("variant") or df.columns[1]

        for _, row in df.iterrows():
            fname = str(row[file_col]).strip()
            label = str(row[label_col]).strip()
            src = img_lookup.get(fname) or img_lookup.get(Path(fname).stem)
            if src:
                copy_image(src, target_split, label, prefix="fgvc")
                copied += 1

    print(f"FGVC-Aircraft copied: {copied} images")


def process_aeroscan(mil_root: Path):
    print("Indexing AeroScan Military images via YOLO .txt labels...")
    copied = 0
    skipped_bg = 0
    seen_classes = set()

    for split in ["train", "val", "test"]:
        split_dir = mil_root / split
        if not split_dir.exists():
            continue

        for img_path in split_dir.iterdir():
            if img_path.suffix.lower() not in IMG_EXTS:
                continue

            # Skip negative background samples (birds/drones)
            if img_path.name.lower().startswith("bg_"):
                skipped_bg += 1
                continue

            txt_path = img_path.with_suffix(".txt")
            if not txt_path.exists():
                skipped_bg += 1
                continue

            lines = [ln.strip() for ln in txt_path.read_text().splitlines() if ln.strip()]
            if not lines:
                skipped_bg += 1
                continue

            # Parse YOLO bounding boxes: class_id x_center y_center width height
            boxes = []
            for ln in lines:
                parts = ln.split()
                if len(parts) >= 5:
                    cls_id = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                    boxes.append((bw * bh, cls_id, xc, yc, bw, bh))

            if not boxes:
                skipped_bg += 1
                continue

            # Select the largest aircraft bounding box in the image
            boxes.sort(key=lambda b: b[0], reverse=True)
            _, cls_id, xc, yc, bw, bh = boxes[0]

            class_name = f"mil_class_{cls_id:02d}"
            seen_classes.add(class_name)

            dest_dir = OUTPUT_DIR / split / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / f"mil_{img_path.stem}.jpg"

            if CROP_AEROSCAN_BOXES:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w, _ = img.shape
                pad = 0.05
                x1 = max(0, int((xc - bw * (0.5 + pad)) * w))
                y1 = max(0, int((yc - bh * (0.5 + pad)) * h))
                x2 = min(w, int((xc + bw * (0.5 + pad)) * w))
                y2 = min(h, int((yc + bh * (0.5 + pad)) * h))
                crop = img[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else img
                cv2.imwrite(str(dest_file), crop)
            else:
                shutil.copy2(img_path, dest_file)

            copied += 1

    print(f"AeroScan Military copied: {copied} images across {len(seen_classes)} classes (skipped {skipped_bg} bg/empty)")


def verify_structure():
    train_classes = {d.name for d in (OUTPUT_DIR / "train").iterdir() if d.is_dir()}
    val_classes = {d.name for d in (OUTPUT_DIR / "val").iterdir() if d.is_dir()}
    test_classes = {d.name for d in (OUTPUT_DIR / "test").iterdir() if d.is_dir()}

    print(f"\nTotal unique classes in train: {len(train_classes)}")
    print(f"Missing in val: {train_classes - val_classes}")
    print(f"Missing in test: {train_classes - test_classes}")


def main():
    fgvc_path = Path(kagglehub.dataset_download("seryouxblaster764/fgvc-aircraft"))
    mil_path = Path(kagglehub.dataset_download("ahnuf05/aeroscan-military-aircraft-classification"))

    process_fgvc(fgvc_path)
    process_aeroscan(mil_path)
    verify_structure()


if __name__ == "__main__":
    main()