"""
YOLOv8 Wildlife Detector Training — 15 Species
================================================
Trains YOLOv8m on the wildlife dataset (15 classes) downloaded by
download_open_images.py.

Training specs:
  • Model:    yolov8m.pt (pretrained)
  • Epochs:   50
  • ImgSize:  416
  • Batch:    16
  • Workers:  2  (thermal safe for laptop)
  • Cache:    ram
  • AMP:      True (mixed precision)
  • Device:   GPU if available

Usage:
    python train_wildlife.py
    python train_wildlife.py --model yolov8n.pt --epochs 10  # quick test
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "wildlife_15_dataset"
DEFAULT_DATA_YAML = DATASET_DIR / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Wildlife Training — 15 Species")
    parser.add_argument("--model", type=str, default=None, help="Pretrained weights (default: yolov8m.pt)")
    parser.add_argument("--data", type=str, default=None, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=416, help="Image size (default: 416)")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (default: 2)")
    parser.add_argument("--device", type=str, default=None, help="Device: '0', 'cpu' (default: auto)")
    parser.add_argument("--name", type=str, default="wildlife_15", help="Experiment name")
    parser.add_argument("--resume", action="store_true", help="Resume training")
    args = parser.parse_args()

    # ── Import ultralytics ────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    # ── Resolve model path ────────────────────────────────────────────────
    if args.model:
        model_path = args.model
    elif (PROJECT_ROOT / "yolov8m.pt").exists():
        model_path = str(PROJECT_ROOT / "yolov8m.pt")
    elif (PROJECT_ROOT / "yolov8n.pt").exists():
        model_path = str(PROJECT_ROOT / "yolov8n.pt")
    else:
        model_path = "yolov8m.pt"  # Ultralytics auto-downloads

    # ── Resolve data.yaml ─────────────────────────────────────────────────
    data_yaml = args.data or str(DEFAULT_DATA_YAML)

    if not Path(data_yaml).exists():
        print(f"✗ data.yaml not found: {data_yaml}")
        print(f"  Run: python download_open_images.py first")
        sys.exit(1)

    with open(data_yaml, "r") as f:
        data_config = yaml.safe_load(f)

    # ── Auto-detect device ────────────────────────────────────────────────
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "0"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"  GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = "cpu"
        print("  ⚠ No GPU detected, using CPU (training will be slow)")

    # ── Print config ──────────────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║        YOLOv8 WILDLIFE DETECTOR — 15 SPECIES TRAINING      ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Model:       {model_path}")
    print(f"  Data:        {data_yaml}")
    print(f"  Classes:     {data_config.get('nc', '?')} ({', '.join(data_config.get('names', []))})")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch}")
    print(f"  Image size:  {args.imgsz}")
    print(f"  Workers:     {args.workers}")
    print(f"  Cache:       ram")
    print(f"  AMP:         True")
    print(f"  Device:      {device}")
    print(f"  Experiment:  {args.name}")
    print()

    # ── Load model ────────────────────────────────────────────────────────
    print("  Loading pretrained model...")
    model = YOLO(model_path)
    print(f"  ✓ Model loaded: {model_path}")

    # ── Train ─────────────────────────────────────────────────────────────
    print(f"\n{'═' * 62}")
    print(f"  STARTING TRAINING — {args.epochs} epochs")
    print(f"{'═' * 62}\n")

    train_kwargs = {
        "data": data_yaml,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": device,
        "workers": args.workers,
        "cache": "ram",
        "amp": True,
        "name": args.name,
        "project": str(PROJECT_ROOT / "runs" / "detect"),
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
        "save": True,
        "save_period": 10,
        "plots": True,
        "patience": 15,          # early stopping
        "cos_lr": True,          # cosine LR schedule
        "warmup_epochs": 3,
        "close_mosaic": 10,      # disable mosaic last 10 epochs
    }

    if args.resume:
        train_kwargs["resume"] = True

    start_time = datetime.now()
    results = model.train(**train_kwargs)
    elapsed = datetime.now() - start_time

    # ── Save best model ───────────────────────────────────────────────────
    best_pt = PROJECT_ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"

    print(f"\n{'═' * 62}")
    print(f"  TRAINING COMPLETE")
    print(f"{'═' * 62}")
    print(f"  Duration: {elapsed}")
    print(f"  Best weights: {best_pt}")

    # ── Evaluate ──────────────────────────────────────────────────────────
    if best_pt.exists():
        print(f"\n  Evaluating on validation set...")
        try:
            best_model = YOLO(str(best_pt))
            val_results = best_model.val(
                data=data_yaml,
                imgsz=args.imgsz,
                batch=args.batch,
                device=device,
                verbose=True,
            )

            summary = {
                "model": model_path,
                "epochs": args.epochs,
                "batch": args.batch,
                "imgsz": args.imgsz,
                "mAP50": float(getattr(val_results, "map50", 0)),
                "mAP50_95": float(getattr(val_results, "map", 0)),
                "precision": float(getattr(val_results, "mp", 0)),
                "recall": float(getattr(val_results, "mr", 0)),
                "training_time": str(elapsed),
                "timestamp": datetime.now().isoformat(),
                "classes": data_config.get("names", []),
            }

            # Save summary
            summary_path = PROJECT_ROOT / "runs" / "detect" / args.name / "training_summary.json"
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

            print(f"\n  ╔══════════════════════════════════════╗")
            print(f"  ║       TRAINING SUMMARY               ║")
            print(f"  ╠══════════════════════════════════════╣")
            print(f"  ║  mAP@0.5:    {summary['mAP50']:.4f}              ║")
            print(f"  ║  mAP@0.5:95: {summary['mAP50_95']:.4f}              ║")
            print(f"  ║  Precision:  {summary['precision']:.4f}              ║")
            print(f"  ║  Recall:     {summary['recall']:.4f}              ║")
            print(f"  ║  Duration:   {elapsed}   ║")
            print(f"  ╚══════════════════════════════════════╝")
            print(f"\n  Saved: {summary_path}")

        except Exception as e:
            print(f"  ⚠ Evaluation error: {e}")

    print(f"\n  Best model: {best_pt}")
    print(f"  Next steps:")
    print(f"    python detect_webcam.py   — real-time webcam detection")
    print(f"    python detect_video.py --input video.mp4   — process video file")
    print()


if __name__ == "__main__":
    main()
