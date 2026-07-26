"""
CNN Wildlife Species Classifier Training (v2 – Hybrid System)
Trains an EfficientNet-B4 classifier for 17 wildlife species + non_animal
recognition with transfer learning from ImageNet.

Two-Stage Pipeline:  YOLOv8L detects → EfficientNet-B4 classifies.
Confidence fusion:   0.6 × classifier + 0.4 × YOLO.

Usage:
    python scripts/train_classifier.py                              # Full training
    python scripts/train_classifier.py --epochs 1 --batch 4         # Quick test
    python scripts/train_classifier.py --model efficientnet_b4       # Best backbone
    python scripts/train_classifier.py --model resnet101             # Alternative
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Species classes  (must match data/datasets/data.yaml)
# 17 wildlife species + 1 non_animal negative class = 18 total
# ---------------------------------------------------------------------------

SPECIES_CLASSES = [
    "tiger", "lion", "leopard", "elephant", "deer",
    "wild_boar", "bear", "wolf", "fox", "monkey", "dog",
    "peacock", "eagle", "owl",
    "snake", "crocodile", "lizard",
    "non_animal",
]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WildlifeDataset:
    """
    PyTorch-compatible dataset for wildlife classification.
    Loads images from the organized dataset directory.
    """

    def __init__(self, root_dir, split="train", transform=None, img_size=224):
        import torch
        from torch.utils.data import Dataset

        self.root_dir = Path(root_dir) / split / "images"
        self.transform = transform
        self.img_size = img_size
        self.classes = SPECIES_CLASSES
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Gather images and infer labels from filename prefix
        self.samples = []
        if self.root_dir.exists():
            for img_path in sorted(self.root_dir.glob("*.jpg")):
                species = img_path.name.split("_")[0]
                if species in self.class_to_idx:
                    self.samples.append((img_path, self.class_to_idx[species]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import torch

        img_path, label = self.samples[idx]

        # Load and preprocess
        image = cv2.imread(str(img_path))
        if image is None:
            # Return a blank image if loading fails
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))

        if self.transform:
            # Albumentations transform expects HWC numpy, returns HWC numpy
            augmented = self.transform(image=image)
            image = augmented["image"]

        # Convert to tensor and normalize
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        image = torch.from_numpy(image).permute(2, 0, 1).float()

        return image, label


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def get_train_augmentation(img_size=300):
    """Build Albumentations augmentation pipeline for training."""
    try:
        import albumentations as A
        return A.Compose([
            A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.MotionBlur(blur_limit=5, p=0.15),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.3),
            A.GaussNoise(var_limit=(5, 25), p=0.2),
            A.CoarseDropout(max_holes=8, max_height=img_size // 16,
                           max_width=img_size // 16, p=0.15),
        ])
    except ImportError:
        print("  ⚠ albumentations not installed, skipping augmentation")
        return None


def build_model(num_classes, backbone="efficientnet_b4", pretrained=True):
    """Build a classification model with transfer learning."""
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
        print(f"  ⚠ Unknown backbone '{backbone}', using efficientnet_b4")
        backbone = "efficientnet_b4"

    print(f"  Building {backbone} with {num_classes} output classes")

    weights = "IMAGENET1K_V1" if pretrained else None
    model = backbone_dict[backbone](weights=weights)

    # Replace final classifier layer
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

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    import torch

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
            acc = 100.0 * correct / total
            avg_loss = running_loss / (batch_idx + 1)
            print(f"\r    Epoch {epoch}: [{batch_idx + 1}/{len(dataloader)}] "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.2f}%", end="", flush=True)

    print()
    return running_loss / len(dataloader), 100.0 * correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on validation/test set."""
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
            correct_k += pred_topk.eq(labels.view(-1, 1).expand_as(pred_topk)).sum().item()
            total += labels.size(0)

    return 100.0 * correct_k / max(total, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CNN Wildlife Classifier Training (v2 Hybrid)")
    parser.add_argument("--data", type=str, default=None,
                        help="Dataset root directory")
    parser.add_argument("--model", type=str, default="efficientnet_b4",
                        choices=["resnet18", "resnet34", "resnet50", "resnet101",
                                 "efficientnet_b0", "efficientnet_b2", "efficientnet_b4"],
                        help="Backbone model (default: efficientnet_b4)")
    parser.add_argument("--epochs", type=int, default=120,
                        help="Number of training epochs (default: 120)")
    parser.add_argument("--batch", type=int, default=12,
                        help="Batch size (default: 12)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--img-size", type=int, default=300,
                        help="Image size (default: 300 for EfficientNet-B4)")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (default: 15)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu' or 'cuda'")
    parser.add_argument("--workers", type=int, default=8,
                        help="DataLoader workers (default: 8)")
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable Albumentations augmentation (default: True)")
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="Disable augmentation")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    # ─── Resolve paths ────────────────────────────────────────
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        dataset_root = args.data or str(project_root / config["paths"]["dataset_root"])
    except Exception:
        dataset_root = args.data or str(project_root / "data" / "datasets")

    # ─── Device ───────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  CNN Wildlife Classifier – Hybrid System v2 Training   ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Backbone:      {args.model}")
    print(f"  Dataset:       {dataset_root}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Batch:         {args.batch}")
    print(f"  LR:            {args.lr}")
    print(f"  Image size:    {args.img_size}")
    print(f"  Device:        {device}")
    print(f"  Classes:       {len(SPECIES_CLASSES)}")
    print(f"  Augmentation:  {'ON' if args.augment else 'OFF'}")
    print()

    # ─── Build augmentation pipeline ──────────────────────────
    train_transform = get_train_augmentation(args.img_size) if args.augment else None

    # ─── Create datasets ─────────────────────────────────────
    print("  Loading datasets...")
    train_dataset = WildlifeDataset(dataset_root, split="train",
                                    transform=train_transform, img_size=args.img_size)
    val_dataset = WildlifeDataset(dataset_root, split="val", img_size=args.img_size)
    test_dataset = WildlifeDataset(dataset_root, split="test", img_size=args.img_size)

    print(f"    Train: {len(train_dataset)} samples")
    print(f"    Val:   {len(val_dataset)} samples")
    print(f"    Test:  {len(test_dataset)} samples")

    if len(train_dataset) == 0:
        print("\n  ✗ No training samples found!")
        print("    Run organize_dataset.py first")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch,
                               shuffle=True, num_workers=args.workers,
                               pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch,
                             shuffle=False, num_workers=args.workers,
                             pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=True)

    # ─── Build model ──────────────────────────────────────────
    model = build_model(len(SPECIES_CLASSES), backbone=args.model, pretrained=True)
    model = model.to(device)

    # ─── Optimizer, scheduler, criterion ──────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # ─── Training loop ────────────────────────────────────────
    models_dir = project_root / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n{'═'*60}")
    print(f"  STARTING TRAINING...")
    print(f"{'═'*60}\n")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)

        # Validate
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"    Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.6f}")

        # Track history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_path = models_dir / "wildlife_classifier_best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "classes": SPECIES_CLASSES,
                "backbone": args.model,
            }, str(best_path))
            print(f"    ⭐ New best! Saved to {best_path}")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\n  ⏹ Early stopping at epoch {epoch} (patience={args.patience})")
            break

    elapsed = time.time() - start_time

    # ─── Final evaluation on test set ─────────────────────────
    print(f"\n{'═'*60}")
    print(f"  EVALUATING ON TEST SET...")
    print(f"{'═'*60}\n")

    # Load best model
    best_path = models_dir / "wildlife_classifier_best.pt"
    if best_path.exists():
        checkpoint = torch.load(str(best_path), map_location=device,
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, preds, labels = evaluate(
        model, test_loader, criterion, device)

    # Top-5 accuracy
    top5_acc = compute_topk_accuracy(model, test_loader, device, k=5)

    # Confusion matrix
    try:
        from sklearn.metrics import confusion_matrix, classification_report
        cm = confusion_matrix(labels, preds)
        report = classification_report(labels, preds,
                                        labels=list(range(len(SPECIES_CLASSES))),
                                        target_names=SPECIES_CLASSES,
                                        zero_division=0)
        print(f"\n  Classification Report:")
        print(report)
    except ImportError:
        cm = None
        report = None
        print("  ⚠ sklearn not available for classification report")

    # ─── Save results ─────────────────────────────────────────
    results = {
        "backbone": args.model,
        "epochs_trained": len(history["train_loss"]),
        "best_val_acc": best_val_acc,
        "test_acc_top1": test_acc,
        "test_acc_top5": top5_acc,
        "test_loss": test_loss,
        "training_time_sec": elapsed,
        "num_classes": len(SPECIES_CLASSES),
        "classes": SPECIES_CLASSES,
        "history": history,
        "timestamp": datetime.now().isoformat(),
    }

    results_path = models_dir / "classifier_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'═'*60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'═'*60}")
    print(f"  Training time:    {elapsed / 60:.1f} minutes")
    print(f"  Best val acc:     {best_val_acc:.2f}%")
    print(f"  Test acc (top-1): {test_acc:.2f}%")
    print(f"  Test acc (top-5): {top5_acc:.2f}%")
    print(f"  Best model:       {models_dir / 'wildlife_classifier_best.pt'}")
    print(f"  Results:          {results_path}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
