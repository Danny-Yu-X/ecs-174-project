import json
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(data_dir: Path, img_size: int = 224, batch_size: int = 64, workers: int = 4):
    # Standard ImageNet normalization used by pretrained ViT-B/16
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True, persistent_workers=True
    )
    return train_loader, val_loader, train_ds.classes


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = criterion(logits, targets)

        total_loss += loss.item() * targets.size(0)
        _, pred_top5 = logits.topk(5, dim=1, largest=True, sorted=True)
        top1_correct += (pred_top5[:, 0] == targets).sum().item()
        top5_correct += (pred_top5 == targets.unsqueeze(1)).any(dim=1).sum().item()
        total += targets.size(0)

    return total_loss / total, top1_correct / total, top5_correct / total


def main():
    data_dir = Path("Data/merged_aircraft").resolve()
    out_dir = Path("runs/vit_cls/aircraft_183_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ViT-B/16 on {device} ({torch.cuda.get_device_name(0)})")

    epochs = 30
    batch_size = 64
    lr = 3e-4

    train_loader, val_loader, class_names = get_dataloaders(
        data_dir, img_size=224, batch_size=batch_size, workers=4
    )
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes | Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    # Save index-to-class-name mapping
    idx_to_class = {str(i): name for i, name in enumerate(class_names)}
    with open(out_dir / "class_names.json", "w") as f:
        json.dump(idx_to_class, f, indent=2)

    # Pretrained ViT-B/16 with drop_path_rate for fine-grained regularization
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=0.1,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    # Linear warmup (3 epochs) + Cosine Annealing
    warmup_epochs = 3
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )

    best_val_top1 = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        total_train = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = criterion(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            total_train += targets.size(0)

        scheduler.step()
        train_loss = running_loss / total_train
        val_loss, val_top1, val_top5 = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Top-1: {val_top1*100:.2f}% | Val Top-5: {val_top5*100:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_top1": val_top1,
            "val_top5": val_top5,
        })

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": "vit_base_patch16_224",
                    "num_classes": num_classes,
                    "state_dict": model.state_dict(),
                    "val_top1": val_top1,
                    "val_top5": val_top5,
                },
                out_dir / "best_vit.pth",
            )
            print(f"  -> Saved new best checkpoint (Val Top-1: {best_val_top1*100:.2f}%)")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best Val Top-1: {best_val_top1*100:.2f}%")


if __name__ == "__main__":
    main()