import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize
from torchvision import datasets, transforms
from ultralytics import YOLO


@torch.no_grad()
def run_two_stage_pipeline(
    detector_weights: str,
    vit_weights: Path,
    test_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    pad_ratio: float = 0.05,
):
    # Stage 1: Frozen COCO-pretrained YOLOv11m detector (COCO class 4 = airplane)
    detector = YOLO(detector_weights)

    # Stage 2: Fine-tuned ViT-B/16 classifier
    ckpt = torch.load(vit_weights, map_location="cpu", weights_only=True)
    num_classes = ckpt["num_classes"]
    vit = timm.create_model(
        ckpt.get("model_name", "vit_base_patch16_224"),
        pretrained=False,
        num_classes=num_classes,
    )
    vit.load_state_dict(ckpt["state_dict"])
    vit.to(device).eval()

    eval_tf = transforms.Compose([
        transforms.Resize(int(224 * 1.14)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    test_ds = datasets.ImageFolder(test_dir)
    image_paths = [s[0] for s in test_ds.samples]
    y_true = np.array([s[1] for s in test_ds.samples])

    all_probs = []
    detected_count = 0

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        # Detect only COCO class 4 (airplane)
        det_results = detector.predict(
            batch_paths, classes=[4], conf=0.25, imgsz=640, device=0, verbose=False
        )

        cropped_tensors = []
        for path, res in zip(batch_paths, det_results):
            img = Image.open(path).convert("RGB")
            w, h = img.size

            if res.boxes is not None and len(res.boxes) > 0:
                # Pick the highest-confidence airplane detection
                best_idx = int(torch.argmax(res.boxes.conf).item())
                x1, y1, x2, y2 = res.boxes.xyxy[best_idx].cpu().numpy()

                bw, bh = x2 - x1, y2 - y1
                x1 = max(0, int(x1 - bw * pad_ratio))
                y1 = max(0, int(y1 - bh * pad_ratio))
                x2 = min(w, int(x2 + bw * pad_ratio))
                y2 = min(h, int(y2 + bh * pad_ratio))

                if x2 > x1 and y2 > y1:
                    img = img.crop((x1, y1, x2, y2))
                    detected_count += 1

            cropped_tensors.append(eval_tf(img))

        batch_tensor = torch.stack(cropped_tensors).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = vit(batch_tensor)
            probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())

    detection_rate = detected_count / len(image_paths)
    return y_true, np.concatenate(all_probs), test_ds.classes, detection_rate


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int):
    y_pred = np.argmax(y_prob, axis=1)
    y_true_bin = label_binarize(y_true, classes=np.arange(num_classes))

    top1 = float(np.mean(y_pred == y_true))
    top5 = float(top_k_accuracy_score(y_true, y_prob, k=5, labels=np.arange(num_classes)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
    roc_auc_micro = float(auc(fpr_micro, tpr_micro))
    roc_auc_macro = float(roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr"))

    prec_micro, rec_micro, _ = precision_recall_curve(y_true_bin.ravel(), y_prob.ravel())
    pr_auc_micro = float(average_precision_score(y_true_bin, y_prob, average="micro"))
    pr_auc_macro = float(average_precision_score(y_true_bin, y_prob, average="macro"))

    return {
        "top1_acc": round(top1, 4),
        "top5_acc": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc_micro": round(roc_auc_micro, 4),
        "roc_auc_macro": round(roc_auc_macro, 4),
        "pr_auc_micro": round(pr_auc_micro, 4),
        "pr_auc_macro": round(pr_auc_macro, 4),
    }, (fpr_micro, tpr_micro, rec_micro, prec_micro)


def main():
    test_dir = Path("Data/merged_aircraft/test").resolve()
    vit_weights = Path("runs/vit_cls/aircraft_183_v1/best_vit.pth")
    eval_dir = Path("runs/eval")
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Running Two-Stage Pipeline: Frozen YOLOv11m Detector -> ViT-B/16 Classifier...")
    y_true, y_prob, class_names, det_rate = run_two_stage_pipeline(
        detector_weights="yolo11m.pt",
        vit_weights=vit_weights,
        test_dir=test_dir,
        device=device,
    )

    metrics, (fpr, tpr, rec, prec) = compute_metrics(y_true, y_prob, len(class_names))
    metrics["yolo_airplane_detection_rate"] = round(det_rate, 4)

    print("\n=== Two-Stage (Frozen YOLOv11m Crop -> ViT-B/16) Test Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Merge into existing test_metrics_summary.json if present
    summary_path = eval_dir / "test_metrics_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["Two-Stage (YOLO Crop -> ViT-B/16)"] = metrics
    summary_path.write_text(json.dumps(summary, indent=2))

    # Save dedicated ablation plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=200)
    axes[0].plot(fpr, tpr, lw=2, color="tab:purple",
                 label=f"Two-Stage YOLO->ViT Micro-ROC (AUC = {metrics['roc_auc_micro']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_title("Two-Stage Pipeline Test ROC Curve", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, color="tab:purple",
                 label=f"Two-Stage YOLO->ViT Micro-PR (AP = {metrics['pr_auc_micro']:.4f})")
    axes[1].set_title("Two-Stage Pipeline Test PR Curve", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(eval_dir / "two_stage_yolo_vit_curves.png")
    plt.close()
    print(f"Saved results to {summary_path} and runs/eval/two_stage_yolo_vit_curves.png")


if __name__ == "__main__":
    main()