import shutil
from pathlib import Path

BASE_DIR = Path("Data/merged_aircraft")

# Map AeroScan folder name -> FGVC target folder name (with dashes/underscores)
OVERLAP_MAP = {
    "C130": "C-130",
    "EF2000": "Eurofighter_Typhoon",
    "F16": "F-16A_B",
    "F18": "F_A-18",
}


def main():
    for split in ["train", "val", "test"]:
        split_dir = BASE_DIR / split
        if not split_dir.exists():
            continue

        for src_name, target_name in OVERLAP_MAP.items():
            src_dir = split_dir / src_name
            dst_dir = split_dir / target_name

            if not src_dir.exists():
                continue

            dst_dir.mkdir(parents=True, exist_ok=True)
            moved = 0
            for img_file in src_dir.iterdir():
                if img_file.is_file():
                    shutil.move(str(img_file), str(dst_dir / img_file.name))
                    moved += 1

            src_dir.rmdir()
            print(f"[{split}] Merged {moved} images from {src_name} -> {target_name}")

    train_classes = {d.name for d in (BASE_DIR / "train").iterdir() if d.is_dir()}
    val_classes = {d.name for d in (BASE_DIR / "val").iterdir() if d.is_dir()}
    test_classes = {d.name for d in (BASE_DIR / "test").iterdir() if d.is_dir()}

    print(f"\nFinal unique classes in train: {len(train_classes)}")
    print(f"Missing in val: {train_classes - val_classes}")
    print(f"Missing in test: {train_classes - test_classes}")


if __name__ == "__main__":
    main()