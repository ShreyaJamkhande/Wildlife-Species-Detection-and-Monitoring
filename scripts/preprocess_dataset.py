"""
Wildlife Dataset Preprocessor
Resizes, normalizes, and generates YOLO-format annotations for the
collected wildlife images. Uses pre-trained YOLOv8 for auto-labeling.

Usage:
    python scripts/preprocess_dataset.py
    python scripts/preprocess_dataset.py --no-auto-label
    python scripts/preprocess_dataset.py --species tiger lion
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# YOLO class mapping  (alphabetical for consistency)
# ---------------------------------------------------------------------------

SPECIES_CLASSES = [
    "bear", "crocodile", "deer", "eagle", "elephant",
    "frog", "leopard", "lion", "lizard", "owl",
    "peacock", "penguin", "salamander", "snake", "tiger", "turtle",
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(SPECIES_CLASSES)}


def get_species_class_id(species_name):
    """Get class index for a species name."""
    name = species_name.lower().strip()
    return CLASS_TO_IDX.get(name, -1)


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image, target_size=(640, 640), apply_clahe=True,
                      apply_denoise=True):
    """
    Preprocess a single image: resize, CLAHE, denoise.

    Args:
        image: Input BGR image
        target_size: (width, height)
        apply_clahe: Apply contrast enhancement
        apply_denoise: Apply denoising

    Returns:
        Preprocessed image
    """
    # Resize with aspect ratio preservation (letterbox)
    h, w = image.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create letterboxed image
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    # CLAHE for contrast enhancement (useful for low-light camera-trap images)
    if apply_clahe:
        lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        canvas = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Gentle denoising
    if apply_denoise:
        canvas = cv2.fastNlMeansDenoisingColored(canvas, None, 5, 5, 7, 21)

    return canvas, scale, (pad_x, pad_y)


# ---------------------------------------------------------------------------
# Auto-labeling with pre-trained YOLOv8
# ---------------------------------------------------------------------------

def auto_label_with_yolo(model, image, species_name, conf_threshold=0.25):
    """
    Use pre-trained YOLOv8 to generate pseudo bounding box annotations.

    Since COCO-trained YOLO knows animals generically, we use its detections
    as bounding boxes and assign our species-specific class ID.

    Returns:
        list of YOLO-format annotation lines:
          class_id x_center y_center width height  (all normalized 0-1)
    """
    results = model(image, verbose=False, conf=conf_threshold)

    # COCO animal class IDs that we care about
    # https://docs.ultralytics.com/datasets/detect/coco/
    # 14=bird, 15=cat, 16=dog, 17=horse, 18=sheep, 19=cow,
    # 20=elephant, 21=bear, 22=zebra, 23=giraffe
    COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

    annotations = []
    h, w = image.shape[:2]
    class_id = get_species_class_id(species_name)

    if class_id < 0:
        return annotations

    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Accept any COCO animal detection
            if cls_id in COCO_ANIMAL_IDS and conf >= conf_threshold:
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Convert to YOLO format (normalized x_center, y_center, w, h)
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                box_w = (x2 - x1) / w
                box_h = (y2 - y1) / h

                # Clamp values
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                box_w = max(0.0, min(1.0, box_w))
                box_h = max(0.0, min(1.0, box_h))

                annotations.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} "
                    f"{box_w:.6f} {box_h:.6f}"
                )

    # If no animal detected by COCO model, create a full-image bounding box
    # (the image is presumably of the species based on the iNaturalist query)
    if not annotations:
        annotations.append(f"{class_id} 0.500000 0.500000 0.900000 0.900000")

    return annotations


def create_full_image_annotation(species_name):
    """Fallback: create a full-image bbox annotation (no YOLO model available)."""
    class_id = get_species_class_id(species_name)
    if class_id < 0:
        return []
    return [f"{class_id} 0.500000 0.500000 0.900000 0.900000"]


# ---------------------------------------------------------------------------
# Main processing logic
# ---------------------------------------------------------------------------

def process_species_directory(species_dir, output_dir, yolo_model=None,
                                target_size=(640, 640), apply_clahe=True,
                                apply_denoise=True, auto_label=True,
                                conf_threshold=0.25):
    """Process all images in a species directory."""
    species_name = species_dir.name
    class_id = get_species_class_id(species_name)
    if class_id < 0:
        print(f"     ⚠ Unknown species: {species_name}, skipping")
        return 0

    # Create output directories
    img_out = Path(output_dir) / "images" / species_name
    lbl_out = Path(output_dir) / "labels" / species_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    # Find all images
    image_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
        image_files.extend(species_dir.glob(ext))

    if not image_files:
        return 0

    processed = 0
    for img_path in image_files:
        try:
            image = cv2.imread(str(img_path))
            if image is None or image.size == 0:
                continue

            # Preprocess
            proc_img, scale, padding = preprocess_image(
                image, target_size=target_size,
                apply_clahe=apply_clahe, apply_denoise=apply_denoise,
            )

            # Save processed image
            out_img_path = img_out / f"{img_path.stem}.jpg"
            cv2.imwrite(str(out_img_path), proc_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Generate annotation
            if auto_label and yolo_model is not None:
                annotations = auto_label_with_yolo(
                    yolo_model, proc_img, species_name, conf_threshold)
            else:
                annotations = create_full_image_annotation(species_name)

            # Save YOLO-format label
            out_lbl_path = lbl_out / f"{img_path.stem}.txt"
            with open(out_lbl_path, "w") as f:
                f.write("\n".join(annotations) + "\n")

            processed += 1

        except Exception as e:
            print(f"     ⚠ Error processing {img_path.name}: {e}")

    return processed


def main():
    parser = argparse.ArgumentParser(description="Wildlife Dataset Preprocessor")
    parser.add_argument("--input", type=str, default=None,
                        help="Input raw images directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Output processed directory")
    parser.add_argument("--no-auto-label", action="store_true",
                        help="Skip YOLO auto-labeling (use full-image boxes)")
    parser.add_argument("--size", type=int, default=640,
                        help="Target image size (default: 640)")
    parser.add_argument("--no-clahe", action="store_true",
                        help="Skip CLAHE contrast enhancement")
    parser.add_argument("--no-denoise", action="store_true",
                        help="Skip denoising")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="YOLO confidence threshold for auto-labeling")
    parser.add_argument("--species", nargs="+", default=None,
                        help="Process only specific species")
    args = parser.parse_args()

    # Load config
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        input_dir = args.input or str(project_root / config["paths"]["raw_images"])
        output_dir = args.output or str(project_root / config["paths"]["processed"])
    except Exception:
        input_dir = args.input or str(project_root / "data" / "raw" / "wildlife")
        output_dir = args.output or str(project_root / "data" / "processed" / "wildlife")

    target_size = (args.size, args.size)
    auto_label = not args.no_auto_label
    apply_clahe = not args.no_clahe
    apply_denoise = not args.no_denoise

    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"✗ Input directory not found: {input_dir}")
        print("  Run collect_wildlife_dataset.py first")
        return

    print("╔══════════════════════════════════════════════════════════╗")
    print("║         Wildlife Dataset Preprocessor                  ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Input:      {input_dir}")
    print(f"  Output:     {output_dir}")
    print(f"  Size:       {target_size[0]}×{target_size[1]}")
    print(f"  CLAHE:      {'Yes' if apply_clahe else 'No'}")
    print(f"  Denoise:    {'Yes' if apply_denoise else 'No'}")
    print(f"  Auto-label: {'Yes' if auto_label else 'No'}")
    print()

    # Load YOLOv8 model for auto-labeling
    yolo_model = None
    if auto_label:
        try:
            from ultralytics import YOLO

            # Try project-local model first, then fall back
            model_path = project_root / "yolov8n.pt"
            if not model_path.exists():
                model_path = project_root / "yolov8s.pt"
            if not model_path.exists():
                model_path = "yolov8n.pt"  # Ultralytics will download

            print(f"  Loading YOLO model: {model_path}")
            yolo_model = YOLO(str(model_path))
            print(f"  ✓ YOLO model loaded")
        except ImportError:
            print("  ⚠ ultralytics not installed, using full-image annotations")
        except Exception as e:
            print(f"  ⚠ Could not load YOLO model: {e}")

    print()

    # Save classes file
    classes_path = Path(output_dir) / "classes.txt"
    classes_path.parent.mkdir(parents=True, exist_ok=True)
    with open(classes_path, "w") as f:
        for cls_name in SPECIES_CLASSES:
            f.write(f"{cls_name}\n")
    print(f"  ✓ classes.txt written ({len(SPECIES_CLASSES)} classes)")

    # Process each species
    total_processed = 0
    species_stats = {}

    for species_dir in sorted(input_path.iterdir()):
        if not species_dir.is_dir():
            continue

        species_name = species_dir.name
        if args.species and species_name not in args.species:
            continue

        num_images = len(list(species_dir.glob("*.jpg")) +
                         list(species_dir.glob("*.jpeg")) +
                         list(species_dir.glob("*.png")))
        if num_images == 0:
            continue

        print(f"\n{'─'*60}")
        print(f"  🦁 {species_name.upper()} ({num_images} images)")
        print(f"{'─'*60}")

        count = process_species_directory(
            species_dir=species_dir,
            output_dir=output_dir,
            yolo_model=yolo_model,
            target_size=target_size,
            apply_clahe=apply_clahe,
            apply_denoise=apply_denoise,
            auto_label=auto_label,
            conf_threshold=args.conf,
        )

        species_stats[species_name] = count
        total_processed += count
        print(f"     ✅ Processed {count}/{num_images} images")

    # Save statistics
    stats = {
        "total_processed": total_processed,
        "target_size": list(target_size),
        "num_classes": len(SPECIES_CLASSES),
        "classes": SPECIES_CLASSES,
        "per_species": species_stats,
        "auto_labeled": auto_label,
        "timestamp": datetime.now().isoformat(),
    }

    stats_path = Path(output_dir) / "preprocessing_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n\n{'═'*60}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'═'*60}")
    print(f"  Total processed: {total_processed}")
    print(f"  Classes:         {len(SPECIES_CLASSES)}")
    print(f"  Output:          {output_dir}")
    print(f"  Classes file:    {classes_path}")
    print(f"  Stats:           {stats_path}")
    print()
    for sp, cnt in sorted(species_stats.items()):
        print(f"    {sp:20s}: {cnt} images")
    print(f"\n{'═'*60}")
    print(f"  Next step: python scripts/organize_dataset.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
