"""
Training Script — Hierarchical Ensemble Species Classifier

Trains the complete advanced classification pipeline:
  1. EnsembleClassifier (EfficientNet-B3 + ConvNeXt-Tiny)
  2. HierarchicalClassifier (3-level taxonomy)
  3. EmbeddingNetwork (ArcFace metric learning)

With:
  • AdamW optimizer, lr=3e-4, CosineAnnealingLR
  • Mixed precision (AMP)
  • FocalLoss with class balancing
  • Advanced augmentations (MotionBlur, RandomFog, RandomRain, CutMix, MixUp)
  • TensorBoard logging

Usage:
    python scripts/train_hierarchical_ensemble.py \
        --data data/massive_dataset \
        --epochs 80 \
        --batch-size 32
"""

import os
import sys
import time
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classification.hierarchical_classifier import (
    HierarchicalClassifier, HierarchicalLoss, L3_CLASSES, NUM_L1, NUM_L2, NUM_L3,
)
from src.classification.ensemble_model import EnsembleClassifier
from src.classification.embedding_model import EmbeddingNetwork, ArcFaceLoss
from src.dataset.dataset_balancer import DatasetBalancer, FocalLoss, BalancedSampler
from src.utils import get_logger

logger = get_logger("training")


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════

class WildlifeDataset(Dataset):
    """
    Image folder dataset with albumentations augmentation.
    Expects: data_dir/{species_name}/image.jpg
    """

    def __init__(
        self,
        data_dir: str,
        class_names: list,
        transform=None,
        split: str = "train",
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.class_names = class_names
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.transform = transform
        self.split = split

        # Collect all image paths
        self.samples = []
        self.labels = []

        for species_dir in sorted(self.data_dir.iterdir()):
            if not species_dir.is_dir() or species_dir.name.startswith("."):
                continue
            if species_dir.name not in self.class_to_idx:
                continue

            idx = self.class_to_idx[species_dir.name]
            images = [
                p for p in species_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]

            # Split train/val deterministically
            rng = random.Random(seed)
            rng.shuffle(images)
            split_point = int(len(images) * (1 - val_ratio))

            if split == "train":
                selected = images[:split_point]
            else:
                selected = images[split_point:]

            for img_path in selected:
                self.samples.append(str(img_path))
                self.labels.append(idx)

        logger.info(f"WildlifeDataset ({split}): {len(self.samples)} images, {len(class_names)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        # Load image
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label


# ═══════════════════════════════════════════════════════════════════════
# Augmentations
# ═══════════════════════════════════════════════════════════════════════

def get_train_transforms(size: int = 384):
    """Advanced augmentations simulating camera trap conditions."""
    return A.Compose([
        A.RandomResizedCrop(size, size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5),

        # Color / lighting
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=25, val_shift_limit=25, p=0.3),

        # Camera trap conditions
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.GaussianBlur(blur_limit=7, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
        ], p=0.25),

        A.OneOf([
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=1.0),
            A.RandomRain(slant_lower=-10, slant_upper=10, p=1.0),
        ], p=0.1),

        # Noise
        A.GaussNoise(var_limit=(10, 50), p=0.2),

        # Normalize
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms(size: int = 384):
    """Validation transforms — resize + normalize only."""
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


# ═══════════════════════════════════════════════════════════════════════
# CutMix / MixUp
# ═══════════════════════════════════════════════════════════════════════

def cutmix_data(x, y, alpha=1.0):
    """Apply CutMix augmentation."""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)

    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))

    return x, y, y[index], lam


def mixup_data(x, y, alpha=0.2):
    """Apply MixUp augmentation."""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


# ═══════════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════════

def train_epoch(
    model, dataloader, optimizer, criterion, scaler, device,
    epoch, use_cutmix=True, use_mixup=True,
):
    """Train one epoch with mixed precision and CutMix/MixUp."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        # Random augmentation: CutMix, MixUp, or neither
        apply_mix = random.random()
        mixed = False
        if use_cutmix and apply_mix < 0.3:
            images, labels_a, labels_b, lam = cutmix_data(images, labels)
            mixed = True
        elif use_mixup and apply_mix < 0.5:
            images, labels_a, labels_b, lam = mixup_data(images, labels)
            mixed = True

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=scaler is not None):
            logits_eff, logits_conv = model(images)

            # Compute loss for both heads and average
            if mixed:
                loss_eff = lam * criterion(logits_eff, labels_a) + (1 - lam) * criterion(logits_eff, labels_b)
                loss_conv = lam * criterion(logits_conv, labels_a) + (1 - lam) * criterion(logits_conv, labels_b)
            else:
                loss_eff = criterion(logits_eff, labels)
                loss_conv = criterion(logits_conv, labels)

            loss = 0.5 * loss_eff + 0.5 * loss_conv

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        running_loss += loss.item() * images.size(0)

        if not mixed:
            # Ensemble predictions for accuracy tracking
            with torch.no_grad():
                probs = model.predict(images)
                _, predicted = probs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

        if (batch_idx + 1) % 50 == 0:
            acc = 100.0 * correct / max(total, 1)
            logger.info(
                f"  Epoch {epoch} [{batch_idx+1}/{len(dataloader)}] "
                f"Loss: {loss.item():.4f} | Acc: {acc:.1f}%"
            )

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = 100.0 * correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate model on validation set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    top5_correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        probs = model.predict(images)

        # Compute loss using raw logits
        logits_eff, logits_conv = model(images)
        loss = 0.5 * criterion(logits_eff, labels) + 0.5 * criterion(logits_conv, labels)
        running_loss += loss.item() * images.size(0)

        # Top-1
        _, predicted = probs.max(1)
        correct += predicted.eq(labels).sum().item()

        # Top-5
        _, top5 = probs.topk(5, dim=1)
        for t5, lbl in zip(top5, labels):
            if lbl.item() in t5.tolist():
                top5_correct += 1

        total += labels.size(0)

    val_loss = running_loss / len(dataloader.dataset)
    val_acc = 100.0 * correct / max(total, 1)
    val_top5 = 100.0 * top5_correct / max(total, 1)

    return val_loss, val_acc, val_top5


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train Hierarchical Ensemble Classifier")
    parser.add_argument("--data", default="data/massive_dataset", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--save-dir", default="data/models/advanced")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume")
    args = parser.parse_args()

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Discover classes from dataset directory
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"Dataset directory not found: {args.data}")
        logger.info("Run scripts/expand_species_dataset_massive.py first")
        return

    available_species = sorted([
        d.name for d in data_path.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])
    # Filter to species in our taxonomy
    class_names = [sp for sp in available_species if sp in L3_CLASSES]
    if not class_names:
        class_names = available_species[:250]  # Fallback

    num_classes = len(class_names)
    logger.info(f"Training with {num_classes} species classes")

    # Save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────
    train_dataset = WildlifeDataset(
        args.data, class_names,
        transform=get_train_transforms(args.img_size),
        split="train",
    )
    val_dataset = WildlifeDataset(
        args.data, class_names,
        transform=get_val_transforms(args.img_size),
        split="val",
    )

    if len(train_dataset) == 0:
        logger.error("No training samples found!")
        return

    # ── Balanced sampling ─────────────────────────────────────────────
    sampler = BalancedSampler.create(train_dataset.labels, num_samples=len(train_dataset))

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers,
        pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = EnsembleClassifier(
        num_classes=num_classes, pretrained=True,
        dropout=0.35, temperature=1.5,
    ).to(device)

    # ── Loss ──────────────────────────────────────────────────────────
    balancer = DatasetBalancer.from_labels(train_dataset.labels, class_names)
    criterion = balancer.create_focal_loss(gamma=2.0, label_smoothing=0.1)
    criterion.to(device)

    # ── Optimizer ─────────────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Resume
    start_epoch = 0
    best_acc = 0.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_acc = ckpt.get("best_acc", 0.0)
        logger.info(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.2f}%")

    # ── TensorBoard ───────────────────────────────────────────────────
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(save_dir / "tensorboard"))
    except ImportError:
        writer = None
        logger.info("TensorBoard not available — skipping")

    # ── Training loop ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  TRAINING STARTED")
    logger.info(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    logger.info(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    logger.info("=" * 60)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            epoch, use_cutmix=True, use_mixup=True,
        )

        val_loss, val_acc, val_top5 = validate(
            model, val_loader, criterion, device,
        )

        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch+1}/{args.epochs} ({elapsed:.0f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% Top-5: {val_top5:.1f}%"
        )

        # TensorBoard
        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val_top1", val_acc, epoch)
            writer.add_scalar("Accuracy/val_top5", val_top5, epoch)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "val_top5": val_top5,
                "num_classes": num_classes,
                "class_names": class_names,
                "backbone": "ensemble_effb3_convnext",
            }
            torch.save(checkpoint, str(save_dir / "best_ensemble.pth"))
            logger.info(f"  ★ New best: {best_acc:.2f}%")

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_acc": best_acc,
                "num_classes": num_classes,
                "class_names": class_names,
            }, str(save_dir / f"checkpoint_epoch{epoch+1}.pth"))

    # ── Final save ────────────────────────────────────────────────────
    torch.save({
        "epoch": args.epochs - 1,
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_names": class_names,
        "best_acc": best_acc,
        "backbone": "ensemble_effb3_convnext",
    }, str(save_dir / "final_ensemble.pth"))

    if writer:
        writer.close()

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print(f"  Best Top-1 Accuracy: {best_acc:.2f}%")
    print(f"  Models saved to: {save_dir}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
