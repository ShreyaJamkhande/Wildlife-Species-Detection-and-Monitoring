"""
YOLOv8L Wildlife Detector Training Script (v2 – Hybrid System)
Fine-tunes YOLOv8L on the organized wildlife dataset for bounding box
detection and localization of 17 wildlife species + non_animal class.

Part of two-stage pipeline: YOLOv8L → EfficientNet-B4 → Confidence Fusion.

Usage:
    python scripts/train_yolo_detector.py                           # Full training
    python scripts/train_yolo_detector.py --epochs 1 --batch 4      # Quick test
    python scripts/train_yolo_detector.py --model yolov8l.pt         # Default (best)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def main():
    parser = argparse.ArgumentParser(description="YOLOv8L Wildlife Detector Training (v2 Hybrid)")
    parser.add_argument("--model", type=str, default=None,
                        help="Pre-trained model path (default: yolov8l.pt)")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=120,
                        help="Number of training epochs (default: 120)")
    parser.add_argument("--batch", type=int, default=12,
                        help="Batch size (default: 12)")
    parser.add_argument("--imgsz", type=int, default=832,
                        help="Image size (default: 832)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu', '0', '0,1' (default: auto)")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience (default: 20)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Initial learning rate (default: 0.01)")
    parser.add_argument("--name", type=str, default="wildlife_yolo",
                        help="Experiment name")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--workers", type=int, default=8,
                        help="DataLoader workers (default: 8)")
    parser.add_argument("--cache", action="store_true", default=True,
                        help="Cache images for faster training")
    args = parser.parse_args()

    # ─── Resolve paths ────────────────────────────────────────
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        dataset_root = project_root / config["paths"]["dataset_root"]
    except Exception:
        dataset_root = project_root / "data" / "datasets"

    data_yaml = args.data or str(dataset_root / "data.yaml")

    # Find best available model (prefer larger models)
    if args.model:
        model_path = args.model
    elif (project_root / "yolov8l.pt").exists():
        model_path = str(project_root / "yolov8l.pt")
    elif (project_root / "yolov8s.pt").exists():
        model_path = str(project_root / "yolov8s.pt")
    elif (project_root / "yolov8n.pt").exists():
        model_path = str(project_root / "yolov8n.pt")
    else:
        model_path = "yolov8l.pt"  # Ultralytics downloads automatically

    print("╔══════════════════════════════════════════════════════════╗")
    print("║     YOLOv8L Wildlife Detector – Hybrid v2 Training     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Model:      {model_path}")
    print(f"  Data:       {data_yaml}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch:      {args.batch}")
    print(f"  Image size: {args.imgsz}")
    print(f"  LR:         {args.lr}")
    print(f"  Patience:   {args.patience}")
    print(f"  Device:     {args.device or 'auto'}")
    print()

    # ─── Check data.yaml exists ───────────────────────────────
    if not Path(data_yaml).exists():
        print(f"  ✗ data.yaml not found: {data_yaml}")
        print("    Run organize_dataset.py first to create the dataset splits")
        return

    # ─── Load and validate data.yaml ──────────────────────────
    with open(data_yaml, "r") as f:
        data_config = yaml.safe_load(f)

    print(f"  Dataset config:")
    print(f"    Classes:   {data_config.get('nc', '?')}")
    print(f"    Train:     {data_config.get('train', '?')}")
    print(f"    Val:       {data_config.get('val', '?')}")
    print(f"    Test:      {data_config.get('test', '?')}")
    print()

    # ─── Import and train ─────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        print("  ✗ ultralytics is not installed!")
        print("    pip install ultralytics")
        return

    print("  Loading model...")
    model = YOLO(model_path)
    print(f"  ✓ Model loaded: {model.model_name if hasattr(model, 'model_name') else model_path}")

    # ─── Training ─────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  STARTING TRAINING...")
    print(f"{'═'*60}\n")

    train_kwargs = {
        "data": data_yaml,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "patience": args.patience,
        "lr0": args.lr,
        "name": args.name,
        "project": str(project_root / "runs" / "detect"),
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
        "save": True,
        "save_period": 10,
        "plots": True,
        "cos_lr": True,
        "warmup_epochs": 3,
        "close_mosaic": 10,
        "workers": args.workers,
        "cache": args.cache,
    }

    if args.device is not None:
        if args.device == "cpu":
            train_kwargs["device"] = "cpu"
        else:
            train_kwargs["device"] = args.device

    if args.resume:
        train_kwargs["resume"] = True

    results = model.train(**train_kwargs)

    # ─── Save best model ──────────────────────────────────────
    models_dir = project_root / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Copy best weights
    best_pt = project_root / "runs" / "detect" / args.name / "weights" / "best.pt"
    if best_pt.exists():
        import shutil
        dst = models_dir / "wildlife_yolo_best.pt"
        shutil.copy2(str(best_pt), str(dst))
        print(f"\n  ✓ Best model saved: {dst}")

    # ─── Evaluate on test set ─────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  EVALUATING ON TEST SET...")
    print(f"{'═'*60}\n")

    try:
        best_model = YOLO(str(best_pt)) if best_pt.exists() else model
        test_results = best_model.val(
            data=data_yaml,
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            verbose=True,
        )

        # Save evaluation results
        eval_results = {
            "model": model_path,
            "epochs": args.epochs,
            "batch_size": args.batch,
            "image_size": args.imgsz,
            "map50": float(getattr(test_results, 'map50', 0)),
            "map": float(getattr(test_results, 'map', 0)),
            "precision": float(getattr(test_results, 'mp', 0)),
            "recall": float(getattr(test_results, 'mr', 0)),
            "timestamp": datetime.now().isoformat(),
        }

        eval_path = models_dir / "yolo_eval_results.json"
        with open(eval_path, "w") as f:
            json.dump(eval_results, f, indent=2)

        print(f"\n  Evaluation Results:")
        print(f"    mAP@0.5:    {eval_results['map50']:.4f}")
        print(f"    mAP@0.5:95: {eval_results['map']:.4f}")
        print(f"    Precision:  {eval_results['precision']:.4f}")
        print(f"    Recall:     {eval_results['recall']:.4f}")
        print(f"    Results:    {eval_path}")

    except Exception as e:
        print(f"  ⚠ Evaluation error: {e}")

    print(f"\n{'═'*60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'═'*60}")
    print(f"  Best model:  {models_dir / 'wildlife_yolo_best.pt'}")
    print(f"  Runs dir:    {project_root / 'runs' / 'detect' / args.name}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
