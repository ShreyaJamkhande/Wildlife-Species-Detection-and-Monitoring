"""
Expanded Wildlife Classifier Training
Trains EfficientNet-B4 on the expanded wildlife dataset (100+ species).
Auto-discovers classes from folder structure. Mixed precision on GPU.

Usage:
    python scripts/train_expanded_classifier.py                     # Full training
    python scripts/train_expanded_classifier.py --epochs 1 --batch 8  # Smoke test
    python scripts/train_expanded_classifier.py --model resnet50      # Alt backbone
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Dataset (folder-per-class, auto-discovers species)
# ---------------------------------------------------------------------------

class WildlifeExpandedDataset:
    """
    Loads images from split directories with folder-per-class structure:
        root/train/Tiger/*.jpg
        root/train/Lion/*.jpg
        ...
    """

    def __init__(self, root_dir, split="train", transform=None, img_size=224):
        import torch

        self.split_dir = Path(root_dir) / split
        self.transform = transform
        self.img_size = img_size

        # Auto-discover classes from folder names
        self.classes = sorted([
            d.name for d in self.split_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Gather all image paths
        self.samples = []
        for class_name in self.classes:
            class_dir = self.split_dir / class_name
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import torch

        img_path, label = self.samples[idx]

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))

        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        # Normalize (ImageNet stats)
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        image = torch.from_numpy(image).permute(2, 0, 1).float()

        return image, label


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def get_train_augmentation(img_size=224):
    """Build training augmentation pipeline."""
    try:
        import albumentations as A
        return A.Compose([
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                                  val_shift_limit=15, p=0.3),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(p=0.15),
            A.CoarseDropout(max_holes=8, max_height=img_size // 16,
                           max_width=img_size // 16, p=0.15),
        ])
    except ImportError:
        print("  [WARN] albumentations not installed, no augmentation")
        return None


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(num_classes, backbone="efficientnet_b4", pretrained=True):
    """Build classification model with transfer learning."""
    import torch
    import torch.nn as nn
    import torchvision.models as models

    backbone_dict = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "resnet101": models.resnet101,
        "efficientnet_b0": models.efficientnet_b0,
        "efficientnet_b2": models.efficientnet_b2,
        "efficientnet_b4": models.efficientnet_b4,
    }

    if backbone not in backbone_dict:
        print(f"  [WARN] Unknown backbone '{backbone}', using efficientnet_b4")
        backbone = "efficientnet_b4"

    print(f"  Building {backbone} with {num_classes} classes")

    weights = "IMAGENET1K_V1" if pretrained else None
    model = backbone_dict[backbone](weights=weights)

    # Replace classifier head
    if backbone.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )
    elif backbone.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    return model


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch,
                    scaler=None):
    """Train one epoch with optional mixed precision."""
    import torch

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(dataloader):
            acc = 100.0 * correct / total
            avg_loss = running_loss / (batch_idx + 1)
            print(f"\r    Epoch {epoch}: [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.2f}%", end="", flush=True)

    print()
    return running_loss / len(dataloader), 100.0 * correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate on validation/test set."""
    import torch

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / max(len(dataloader), 1)
    accuracy = 100.0 * correct / max(total, 1)
    return avg_loss, accuracy, all_preds, all_labels


def compute_topk_accuracy(model, dataloader, device, k=5):
    """Compute top-k accuracy."""
    import torch

    model.eval()
    correct_k = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, pred_topk = outputs.topk(min(k, outputs.size(1)), 1, True, True)
            correct_k += pred_topk.eq(
                labels.view(-1, 1).expand_as(pred_topk)
            ).sum().item()
            total += labels.size(0)

    return 100.0 * correct_k / max(total, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Expanded Wildlife Classifier Training")
    parser.add_argument("--data", type=str, default=None,
                        help="Dataset root (default: data/datasets_expanded)")
    parser.add_argument("--model", type=str, default="efficientnet_b4",
                        choices=["resnet18", "resnet34", "resnet50", "resnet101",
                                 "efficientnet_b0", "efficientnet_b2",
                                 "efficientnet_b4"],
                        help="Backbone (default: efficientnet_b4)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from best checkpoint")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Image size (default: 224)")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (default: 15)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu' or 'cuda'")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader workers (default: 4)")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable augmentation")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    # Paths
    dataset_root = args.data or str(
        project_root / "data" / "datasets_expanded")

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = (not args.no_amp) and device.type == "cuda"

    print("=" * 60)
    print("  Expanded Wildlife Classifier Training")
    print("=" * 60)
    print()
    print(f"  Backbone:    {args.model}")
    print(f"  Dataset:     {dataset_root}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch:       {args.batch}")
    print(f"  LR:          {args.lr}")
    print(f"  Image size:  {args.img_size}")
    print(f"  Device:      {device}")
    print(f"  Mixed prec:  {'ON' if use_amp else 'OFF'}")
    print(f"  Augment:     {'OFF' if args.no_augment else 'ON'}")
    print()

    # Augmentation
    train_transform = None if args.no_augment else get_train_augmentation(
        args.img_size)

    # Datasets
    print("  Loading datasets...")
    train_dataset = WildlifeExpandedDataset(
        dataset_root, split="train", transform=train_transform,
        img_size=args.img_size)
    val_dataset = WildlifeExpandedDataset(
        dataset_root, split="val", img_size=args.img_size)
    test_dataset = WildlifeExpandedDataset(
        dataset_root, split="test", img_size=args.img_size)

    num_classes = len(train_dataset.classes)
    print(f"  Classes:     {num_classes}")
    print(f"  Train:       {len(train_dataset)} samples")
    print(f"  Val:         {len(val_dataset)} samples")
    print(f"  Test:        {len(test_dataset)} samples")

    if len(train_dataset) == 0:
        print("\n  [ERROR] No training samples found!")
        print("  Run prepare_expanded_training.py first")
        return

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # Model
    model = build_model(num_classes, backbone=args.model, pretrained=True)
    model = model.to(device)

    # Optimizer, scheduler, criterion
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Training
    models_dir = project_root / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # Resume capability
    start_epoch = 1
    if args.resume:
        best_path = models_dir / "expanded_classifier_best.pt"
        if best_path.exists():
            print(f"  Resuming from checkpoint: {best_path}")
            checkpoint = torch.load(str(best_path), map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_acc = checkpoint["val_acc"]
            
            # Fast-forward scheduler
            for _ in range(checkpoint["epoch"]):
                scheduler.step()
                
            print(f"    Resuming at epoch {start_epoch} with val_acc {best_val_acc:.2f}%")
        else:
            print(f"  [WARN] No checkpoint found at {best_path}, starting fresh")

    print()
    print("=" * 60)
    print("  STARTING TRAINING")
    print("=" * 60)
    print()

    start_time = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            scaler=scaler)

        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, device)

        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        print(f"    Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {lr:.6f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_path = models_dir / "expanded_classifier_best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "classes": train_dataset.classes,
                "num_classes": num_classes,
                "backbone": args.model,
            }, str(best_path))
            print(f"    ** New best! Saved ({val_acc:.2f}%)")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - start_time

    # Final test evaluation
    print()
    print("=" * 60)
    print("  EVALUATING ON TEST SET")
    print("=" * 60)
    print()

    best_path = models_dir / "expanded_classifier_best.pt"
    if best_path.exists():
        checkpoint = torch.load(str(best_path), map_location=device,
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, preds, labels = evaluate(
        model, test_loader, criterion, device)
    top5_acc = compute_topk_accuracy(model, test_loader, device, k=5)

    # Classification report
    try:
        from sklearn.metrics import classification_report
        report = classification_report(
            labels, preds,
            labels=list(range(num_classes)),
            target_names=train_dataset.classes,
            zero_division=0)
        print("  Classification Report:")
        print(report)
    except ImportError:
        report = None
        print("  [WARN] sklearn not available for report")

    # Save results
    results = {
        "backbone": args.model,
        "num_classes": num_classes,
        "classes": train_dataset.classes,
        "epochs_trained": len(history["train_loss"]),
        "best_val_acc": best_val_acc,
        "test_acc_top1": test_acc,
        "test_acc_top5": top5_acc,
        "test_loss": test_loss,
        "training_time_sec": elapsed,
        "history": history,
        "timestamp": datetime.now().isoformat(),
    }

    results_path = models_dir / "expanded_classifier_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print()
    print("=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Time:         {elapsed / 60:.1f} minutes")
    print(f"  Classes:      {num_classes}")
    print(f"  Best val acc: {best_val_acc:.2f}%")
    print(f"  Test top-1:   {test_acc:.2f}%")
    print(f"  Test top-5:   {top5_acc:.2f}%")
    print(f"  Model:        {best_path}")
    print(f"  Results:      {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
