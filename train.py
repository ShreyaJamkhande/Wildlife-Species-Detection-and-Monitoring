"""
YOLOv8 Wildlife Training (15 classes)

Trains a YOLOv8 model using ultralytics and the dataset exported by dataset.py.
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data.yaml"
PRETRAINED = PROJECT_ROOT / "yolov8m.pt"


def main() -> None:
    if not DATA_YAML.exists():
        print(f"ERROR: data.yaml not found at: {DATA_YAML}")
        print("Run: python dataset.py first")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("ultralytics and dependencies are not installed in this venv.") from e

    model_path = str(PRETRAINED) if PRETRAINED.exists() else "yolov8m.pt"

    # Training config (strict, as requested)
    train_kwargs = dict(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=416,
        batch=16,
        device="0",
        workers=2,
        cache="ram",
        amp=True,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="wildlife_model",
        exist_ok=True,
        verbose=True,
    )

    print("=" * 70)
    print("Training YOLOv8 (15 wildlife classes)")
    print(f"  Model:     {model_path}")
    print(f"  Data:      {DATA_YAML}")
    print(f"  Output:    {PROJECT_ROOT / 'runs' / 'detect' / 'wildlife_model'}")
    print("=" * 70)

    model = YOLO(model_path)
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()

