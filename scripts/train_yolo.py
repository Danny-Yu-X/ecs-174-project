import json
from pathlib import Path
from ultralytics import YOLO


def main():
    # Ensure path matches your capitalized 'Data' folder
    data_dir = Path("Data/merged_aircraft").resolve()
    if not (data_dir / "train").exists():
        raise FileNotFoundError(f"Dataset not found at {data_dir}")

    # Load pretrained YOLO classification backbone (yolo11m-cls.pt or yolo26m-cls.pt)
    model = YOLO("yolo11m-cls.pt")

    # Train on RTX 5080 eGPU
    model.train(
        data=str(data_dir),
        epochs=50,
        imgsz=224,                  # Standard classification resolution (use 384 or 640 for finer detail if VRAM/time allows)
        batch=64,                   # Fits comfortably in 16GB VRAM on RTX 5080
        device=0,                   # RTX 5080 eGPU
        workers=4,                  # Prevents Thunderbolt/USB4 I/O bottleneck
        optimizer="AdamW",
        lr0=1e-3,
        cos_lr=True,
        patience=10,                # Early stopping if val accuracy plateaus for 10 epochs
        project="runs/yolo_cls",
        name="aircraft_183_v1",
        exist_ok=True,
    )

    # Load best checkpoint and evaluate on the unseen test split
    best_weights = Path("runs/yolo_cls/aircraft_183_v1/weights/best.pt")
    best_model = YOLO(str(best_weights))

    test_metrics = best_model.val(
        data=str(data_dir),
        split="test",
        imgsz=224,
        batch=64,
        device=0,
        workers=4,
    )

    print(f"\nTest Top-1 Accuracy: {test_metrics.top1:.4f}")
    print(f"Test Top-5 Accuracy: {test_metrics.top5:.4f}")

    # Save index-to-aircraft-name mapping for ROC / PR curve scripts
    mapping_path = Path("runs/yolo_cls/aircraft_183_v1/class_names.json")
    with open(mapping_path, "w") as f:
        json.dump(best_model.names, f, indent=2)
    print(f"Saved class mapping to {mapping_path}")


if __name__ == "__main__":
    main()