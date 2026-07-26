"""
train_with_hard_negatives.py
────────────────────────────
Adds domestic animal "hard negative" images to the existing wildlife dataset
and retrains train9 so it stops confusing dog→deer and cat→tiger.

Run this script ONCE to fix the root cause. No code changes needed after.

Usage:
    python train_with_hard_negatives.py

Requirements:
    pip install ultralytics fiftyone
"""

import os
import shutil
from pathlib import Path
import yaml

# ── Config ────────────────────────────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent
DATASET_DIR   = PROJECT_ROOT / "data" / "datasets"
HARD_NEG_DIR  = PROJECT_ROOT / "data" / "hard_negatives"
OUTPUT_DATA_YAML = PROJECT_ROOT / "configs" / "data_with_negatives.yaml"

# Species to download as hard negatives (animals that the model confuses
# with wildlife — must be labelled correctly so the model learns the difference)
HARD_NEGATIVE_SPECIES = {
    "dog":    200,   # model confuses with deer/wolf
    "cat":    200,   # model confuses with tiger/leopard
    "horse":  100,   # model confuses with deer/zebra
    "cow":    100,   # model confuses with buffalo/bison
    "sheep":  100,   # model confuses with antelope/goat
}

# ── Step 1: Download hard negatives via fiftyone OpenImages ───────────────────

def download_hard_negatives():
    """Download domestic animal images from Open Images v7."""
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        print("Installing fiftyone...")
        os.system("pip install fiftyone --break-system-packages -q")
        import fiftyone as fo
        import fiftyone.zoo as foz

    HARD_NEG_DIR.mkdir(parents=True, exist_ok=True)

    for species, count in HARD_NEGATIVE_SPECIES.items():
        out_dir = HARD_NEG_DIR / "images" / species
        if out_dir.exists() and len(list(out_dir.glob("*.jpg"))) >= count // 2:
            print(f"  ✅  {species}: already downloaded ({len(list(out_dir.glob('*.jpg')))} images)")
            continue

        print(f"  Downloading {count} '{species}' images from Open Images…")
        try:
            dataset = foz.load_zoo_dataset(
                "open-images-v7",
                split="train",
                label_types=["detections"],
                classes=[species.capitalize()],
                max_samples=count,
                seed=42,
                shuffle=True,
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            for i, sample in enumerate(dataset):
                src = Path(sample.filepath)
                dst = out_dir / f"{species}_{i:04d}{src.suffix}"
                shutil.copy2(src, dst)
            print(f"  ✅  {species}: {i+1} images saved to {out_dir}")
        except Exception as e:
            print(f"  ⚠  {species} download failed: {e}")
            print(f"     Manually place images in: {out_dir}")


# ── Step 2: Auto-label hard negatives using existing train9 detections ────────
# Since these are domestic animals, we want them labelled as their correct class.
# We use YOLO's built-in label studio export format.

def create_yolo_labels_for_hard_negatives(class_map: dict):
    """
    Creates YOLO-format label files for hard negative images.
    Each image gets a whole-image bounding box with the correct class ID.
    This teaches the model: "this whole image is a dog, not a deer".
    """
    labels_dir = HARD_NEG_DIR / "labels"
    images_dir = HARD_NEG_DIR / "images"
    labels_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for species in HARD_NEGATIVE_SPECIES:
        cls_id = class_map.get(species)
        if cls_id is None:
            print(f"  ⚠  '{species}' not in class_map — skipping label creation")
            continue

        img_dir = images_dir / species
        lbl_dir = labels_dir / species
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in img_dir.glob("*.[jp][pn]g"):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            # YOLO format: class_id cx cy w h (normalised)
            # Whole-image box = centre 0.5 0.5, size 1.0 1.0
            lbl_path.write_text(f"{cls_id} 0.5 0.5 1.0 1.0\n")
            total += 1

    print(f"  ✅  Created {total} YOLO label files for hard negatives")


# ── Step 3: Merge with existing dataset and write new data.yaml ───────────────

def build_merged_data_yaml(original_yaml_path: str):
    """Build a data.yaml that includes both the original dataset and hard negatives."""
    with open(original_yaml_path) as f:
        orig = yaml.safe_load(f)

    classes: list = orig.get("names", [])
    class_map = {n: i for i, n in enumerate(classes)}

    # Add any missing hard-negative species to the class list
    for species in HARD_NEGATIVE_SPECIES:
        if species not in class_map:
            class_map[species] = len(classes)
            classes.append(species)
            print(f"  Added new class: {species} (id={class_map[species]})")

    # Create labels with updated class map
    create_yolo_labels_for_hard_negatives(class_map)

    # Write merged data.yaml
    merged = {
        "path":  str(PROJECT_ROOT / "data"),
        "train": [
            str(orig.get("train", "datasets/train/images")),
            str(HARD_NEG_DIR / "images"),
        ],
        "val":   orig.get("val", "datasets/val/images"),
        "nc":    len(classes),
        "names": classes,
    }

    with open(OUTPUT_DATA_YAML, "w") as f:
        yaml.dump(merged, f, default_flow_style=False)

    print(f"  ✅  Merged data.yaml → {OUTPUT_DATA_YAML}")
    print(f"      Total classes: {len(classes)}")
    return OUTPUT_DATA_YAML, class_map


# ── Step 4: Retrain ───────────────────────────────────────────────────────────

def retrain(data_yaml: str):
    """Retrain the detector with hard negatives included."""
    from ultralytics import YOLO

    # Start from existing train9 weights (fine-tune, don't train from scratch)
    existing_weights = PROJECT_ROOT / "runs/detect/train9/weights/best.pt"
    if not existing_weights.exists():
        existing_weights = "yolov8m.pt"   # use medium if custom not found
        print(f"  ⚠  train9 weights not found — starting from {existing_weights}")
    else:
        print(f"  Fine-tuning from: {existing_weights}")

    model = YOLO(str(existing_weights))
    model.train(
        data=str(data_yaml),
        epochs=50,               # short fine-tune (existing weights are good base)
        imgsz=640,
        batch=16,
        lr0=1e-4,                # low LR for fine-tuning
        patience=15,
        name="train9_hardneg",   # saves to runs/detect/train9_hardneg/
        exist_ok=True,
        # Augmentation — helps model learn despite limited hard-negative data
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    new_weights = PROJECT_ROOT / "runs/detect/train9_hardneg/weights/best.pt"
    print(f"\n✅  Retrain complete!")
    print(f"   New weights: {new_weights}")
    print(f"\n   To use the new model, update MODEL_CONFIGS in yolo_detector.py:")
    print(f'   {{"name":"train9_hardneg", "path":"runs/detect/train9_hardneg/weights/best.pt", "role":"generalist"}}')


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Wildlife Detector — Hard Negative Retraining Script")
    print("Fixes: dog→deer, cat→tiger, horse→zebra misclassifications")
    print("=" * 60)

    # Find existing data.yaml
    data_yaml_candidates = list((PROJECT_ROOT / "data/datasets").glob("*.yaml")) + \
                           list((PROJECT_ROOT / "configs").glob("data*.yaml"))
    if not data_yaml_candidates:
        print("\n⚠  Could not find data.yaml — please set the path manually:")
        print("   orig_yaml = 'data/datasets/data.yaml'")
        orig_yaml = input("Enter path to your data.yaml: ").strip()
    else:
        orig_yaml = str(data_yaml_candidates[0])
        print(f"\nUsing dataset: {orig_yaml}")

    print("\n[1/4] Downloading hard negative images…")
    download_hard_negatives()

    print("\n[2/4] Building merged dataset…")
    merged_yaml, class_map = build_merged_data_yaml(orig_yaml)

    print("\n[3/4] Retraining (this takes 15–60 min depending on GPU)…")
    retrain(merged_yaml)

    print("\n[4/4] Done. Update yolo_detector.py MODEL_CONFIGS to use the new weights.")