import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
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
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ultralytics import YOLO


@torch.no_grad()
def predict_timm(weights_path: Path, test_dir: Path, device: torch.device, batch_size: int = 64):
    """Runs inference on the test set for any timm model checkpoint (ViT, ConvNeXt, ResNet)."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    num_classes = ckpt["num_classes"]

    model = timm.create_model(
        ckpt.get("model_name", "vit_base_patch16_224"),
        pretrained=False,
        num_classes=num_classes,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    eval_tf = transforms.Compose([
        transforms.Resize(int(224 * 1.14)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_probs = []
    all_targets = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())

    return np.concatenate(all_targets), np.concatenate(all_probs), test_ds.classes


def predict_yolo(weights_path: Path, test_dir: Path, batch_size: int = 64):
    """Runs inference on the test set for Ultralytics YOLO classification weights."""
    model = YOLO(str(weights_path))
    test_ds = datasets.ImageFolder(test_dir)
    image_paths = [s[0] for s in test_ds.samples]
    y_true = np.array([s[1] for s in test_ds.samples])

    all_probs = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        results = model.predict(batch_paths, imgsz=224, device=0, verbose=False)
        for r in results:
            all_probs.append(r.probs.data.cpu().numpy())

    return y_true, np.array(all_probs), test_ds.classes


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int):
    """Computes Top-1, Top-5, Macro F1, Micro/Macro ROC-AUC, and Micro/Macro PR-AUC."""
    y_pred = np.argmax(y_prob, axis=1)
    y_true_bin = label_binarize(y_true, classes=np.arange(num_classes))

    top1 = float(np.mean(y_pred == y_true))
    top5 = float(top_k_accuracy_score(y_true, y_prob, k=5, labels=np.arange(num_classes)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    # Micro-average ROC & PR
    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
    roc_auc_micro = float(auc(fpr_micro, tpr_micro))

    prec_micro, rec_micro, _ = precision_recall_curve(y_true_bin.ravel(), y_prob.ravel())
    pr_auc_micro = float(average_precision_score(y_true_bin, y_prob, average="micro"))
    pr_auc_macro = float(average_precision_score(y_true_bin, y_prob, average="macro"))
    roc_auc_macro = float(roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr"))

    # Macro-average ROC curve interpolation across all 183 classes
    all_fpr = np.linspace(0, 1, 500)
    mean_tpr = np.zeros_like(all_fpr)
    for c in range(num_classes):
        fpr_c, tpr_c, _ = roc_curve(y_true_bin[:, c], y_prob[:, c])
        mean_tpr += np.interp(all_fpr, fpr_c, tpr_c)
    mean_tpr /= num_classes

    return {
        "metrics": {
            "top1_acc": round(top1, 4),
            "top5_acc": round(top5, 4),
            "macro_f1": round(macro_f1, 4),
            "roc_auc_micro": round(roc_auc_micro, 4),
            "roc_auc_macro": round(roc_auc_macro, 4),
            "pr_auc_micro": round(pr_auc_micro, 4),
            "pr_auc_macro": round(pr_auc_macro, 4),
        },
        "curves": {
            "fpr_micro": fpr_micro,
            "tpr_micro": tpr_micro,
            "fpr_macro": all_fpr,
            "tpr_macro": mean_tpr,
            "prec_micro": prec_micro,
            "rec_micro": rec_micro,
        },
        "per_class_f1": per_class_f1,
    }


def plot_curves(results_dict: dict, out_path: Path):
    """Generates side-by-side ROC and Precision-Recall curves for all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=200)

    # Left: ROC Curves (Micro & Macro)
    ax_roc = axes[0]
    for model_name, res in results_dict.items():
        c = res["curves"]
        m = res["metrics"]
        ax_roc.plot(
            c["fpr_micro"], c["tpr_micro"], lw=2,
            label=f"{model_name} Micro-ROC (AUC = {m['roc_auc_micro']:.4f})"
        )
        ax_roc.plot(
            c["fpr_macro"], c["tpr_macro"], lw=2, linestyle="--",
            label=f"{model_name} Macro-ROC (AUC = {m['roc_auc_macro']:.4f})"
        )
    ax_roc.plot([0, 1], [0, 1], "k:", lw=1, label="Random Chance")
    ax_roc.set_title("Test ROC Curves (183 Aircraft Classes)", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(alpha=0.3)

    # Right: Micro-Average Precision-Recall Curves
    ax_pr = axes[1]
    for model_name, res in results_dict.items():
        c = res["curves"]
        m = res["metrics"]
        ax_pr.plot(
            c["rec_micro"], c["prec_micro"], lw=2,
            label=f"{model_name} Micro-PR (AP = {m['pr_auc_micro']:.4f}, Macro AP = {m['pr_auc_macro']:.4f})"
        )
    ax_pr.set_title("Test Precision-Recall Curves (183 Aircraft Classes)", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8.5)
    ax_pr.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved ROC & PR comparison plot to {out_path}")


def main():
    test_dir = Path("Data/merged_aircraft/test").resolve()
    eval_dir = Path("runs/eval")
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_to_eval = {}
    class_names = None

    # 1. YOLOv11m-cls
    yolo_weights = Path("runs/classify/runs/yolo_cls/aircraft_183_v1/weights/best.pt")
    if yolo_weights.exists():
        print("Evaluating YOLOv11m-cls on test split...")
        y_true, y_prob, class_names = predict_yolo(yolo_weights, test_dir)
        models_to_eval["YOLOv11m-cls"] = compute_metrics(y_true, y_prob, len(class_names))

    # 2. Vision Transformer (ViT-B/16)
    vit_weights = Path("runs/vit_cls/aircraft_183_v1/best_vit.pth")
    if vit_weights.exists():
        print("Evaluating ViT-B/16 on test split...")
        y_true, y_prob, class_names = predict_timm(vit_weights, test_dir, device)
        models_to_eval["ViT-B/16"] = compute_metrics(y_true, y_prob, len(class_names))

    # 3. CNN Baseline (ConvNeXt-Small / ResNet50)
    cnn_weights = Path("runs/cnn_cls/aircraft_183_v1/best_cnn.pth")
    if cnn_weights.exists():
        print("Evaluating CNN Baseline on test split...")
        y_true, y_prob, class_names = predict_timm(cnn_weights, test_dir, device)
        models_to_eval["CNN (ConvNeXt-Small)"] = compute_metrics(y_true, y_prob, len(class_names))

    if not models_to_eval:
        raise FileNotFoundError("No trained model checkpoints found to evaluate.")

    summary = {}
    f1_df = pd.DataFrame({"class_name": class_names})

    for name, res in models_to_eval.items():
        summary[name] = res["metrics"]
        f1_df[f"{name}_f1"] = res["per_class_f1"]
        print(f"\n=== {name} Test Results ===")
        for k, v in res["metrics"].items():
            print(f"  {k}: {v}")

    with open(eval_dir / "test_metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    f1_df.to_csv(eval_dir / "per_class_f1.csv", index=False)
    plot_curves(models_to_eval, eval_dir / "roc_pr_curves.png")


if __name__ == "__main__":
    main()