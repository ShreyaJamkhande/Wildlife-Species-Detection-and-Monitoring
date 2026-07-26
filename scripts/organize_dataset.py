"""
Wildlife Dataset Organizer
Splits preprocessed data into train/val/test sets in YOLO-compatible format
and generates the data.yaml file for Ultralytics training.

Usage:
    python scripts/organize_dataset.py
    python scripts/organize_dataset.py --ratio 0.8 0.1 0.1
"""

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter

import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Default class list (must match preprocess_dataset.py)
# ---------------------------------------------------------------------------

SPECIES_CLASSES = [
    "bear", "crocodile", "deer", "eagle", "elephant",
    "frog", "leopard", "lion", "lizard", "owl",
    "peacock", "penguin", "salamander", "snake", "tiger", "turtle",
]


def gather_image_label_pairs(processed_dir):
    """
    Gather all (image_path, label_path) pairs grouped by species.

    Expected layout:
        processed_dir/images/{species}/*.jpg
        processed_dir/labels/{species}/*.txt
    """
    images_root = Path(processed_dir) / "images"
    labels_root = Path(processed_dir) / "labels"

    pairs_by_species = {}

    if not images_root.exists():
        print(f"  ✗ Images directory not found: {images_root}")
        return pairs_by_species

    for species_dir in sorted(images_root.iterdir()):
        if not species_dir.is_dir():
            continue

        species_name = species_dir.name
        pairs = []

        for img_path in species_dir.glob("*.jpg"):
            lbl_path = labels_root / species_name / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
            else:
                # Image without annotation — still include it
                pairs.append((img_path, None))

        if pairs:
            pairs_by_species[species_name] = pairs

    return pairs_by_species


def stratified_split(pairs_by_species, train_ratio=0.70, val_ratio=0.15,
                      test_ratio=0.15, seed=42):
    """
    Perform stratified split maintaining species distribution.

    Returns:
        (train_pairs, val_pairs, test_pairs) — each a list of (img, lbl) tuples
    """
    random.seed(seed)

    train_pairs = []
    val_pairs = []
    test_pairs = []

    for species, pairs in pairs_by_species.items():
        random.shuffle(pairs)
        n = len(pairs)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        # Remainder goes to test
        n_test = n - n_train - n_val
        if n_test < 0:
            n_test = 0
            n_val = n - n_train

        train_pairs.extend(pairs[:n_train])
        val_pairs.extend(pairs[n_train:n_train + n_val])
        test_pairs.extend(pairs[n_train + n_val:])

    return train_pairs, val_pairs, test_pairs


def copy_pairs_to_split(pairs, split_name, dataset_root):
    """Copy image/label pairs into the split directory."""
    img_dir = Path(dataset_root) / split_name / "images"
    lbl_dir = Path(dataset_root) / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for img_path, lbl_path in pairs:
        try:
            dst_img = img_dir / img_path.name
            # Avoid filename collisions by prefixing species name
            species = img_path.parent.name
            unique_name = f"{species}_{img_path.name}"
            dst_img = img_dir / unique_name

            shutil.copy2(str(img_path), str(dst_img))

            if lbl_path and lbl_path.exists():
                dst_lbl = lbl_dir / f"{species}_{lbl_path.name}"
                shutil.copy2(str(lbl_path), str(dst_lbl))

            copied += 1
        except Exception as e:
            print(f"     ⚠ Error copying {img_path.name}: {e}")

    return copied


def generate_data_yaml(dataset_root, classes):
    """Generate data.yaml for Ultralytics YOLOv8 training."""
    dataset_root = Path(dataset_root).resolve()

    data = {
        "path": str(dataset_root),
        "train": str(dataset_root / "train" / "images"),
        "val": str(dataset_root / "val" / "images"),
        "test": str(dataset_root / "test" / "images"),
        "nc": len(classes),
        "names": classes,
    }

    yaml_path = dataset_root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    return yaml_path


def compute_statistics(dataset_root, classes):
    """Compute per-split and per-class statistics."""
    stats = {"splits": {}, "total_images": 0, "num_classes": len(classes)}

    for split in ["train", "val", "test"]:
        split_dir = Path(dataset_root) / split / "images"
        if not split_dir.exists():
            stats["splits"][split] = {"total": 0, "per_class": {}}
            continue

        images = list(split_dir.glob("*.jpg"))
        class_counts = Counter()

        for img in images:
            # Filename format: {species}_{original}.jpg
            species = img.name.split("_")[0]
            class_counts[species] += 1

        stats["splits"][split] = {
            "total": len(images),
            "per_class": dict(class_counts),
        }
        stats["total_images"] += len(images)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Wildlife Dataset Organizer")
    parser.add_argument("--input", type=str, default=None,
                        help="Processed data directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Dataset output directory")
    parser.add_argument("--ratio", nargs=3, type=float,
                        default=[0.70, 0.15, 0.15],
                        help="Train/val/test split ratios (default: 0.70 0.15 0.15)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing split directories before organizing")
    args = parser.parse_args()

    # Load config
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        input_dir = args.input or str(project_root / config["paths"]["processed"])
        output_dir = args.output or str(project_root / config["paths"]["dataset_root"])
    except Exception:
        input_dir = args.input or str(project_root / "data" / "processed" / "wildlife")
        output_dir = args.output or str(project_root / "data" / "datasets")

    train_r, val_r, test_r = args.ratio
    assert abs(train_r + val_r + test_r - 1.0) < 0.01, \
        f"Ratios must sum to 1.0, got {train_r + val_r + test_r}"

    print("╔══════════════════════════════════════════════════════════╗")
    print("║          Wildlife Dataset Organizer                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Input:      {input_dir}")
    print(f"  Output:     {output_dir}")
    print(f"  Split:      train={train_r} val={val_r} test={test_r}")
    print(f"  Seed:       {args.seed}")
    print(f"  Classes:    {len(SPECIES_CLASSES)}")
    print()

    # Gather pairs
    pairs_by_species = gather_image_label_pairs(input_dir)
    total_pairs = sum(len(v) for v in pairs_by_species.values())

    if total_pairs == 0:
        print("  ✗ No image-label pairs found!")
        print("    Run preprocess_dataset.py first")
        return

    print(f"  Found {total_pairs} image-label pairs across "
          f"{len(pairs_by_species)} species:")
    for sp, pairs in sorted(pairs_by_species.items()):
        print(f"    {sp:20s}: {len(pairs)} pairs")

    # Clean existing splits if requested
    if args.clean:
        for split in ["train", "val", "test"]:
            split_dir = Path(output_dir) / split
            if split_dir.exists():
                shutil.rmtree(str(split_dir))
                print(f"  🗑 Cleaned {split_dir}")

    # Perform stratified split
    print(f"\n  Splitting dataset...")
    train_pairs, val_pairs, test_pairs = stratified_split(
        pairs_by_species, train_r, val_r, test_r, args.seed
    )

    print(f"    Train: {len(train_pairs)}")
    print(f"    Val:   {len(val_pairs)}")
    print(f"    Test:  {len(test_pairs)}")

    # Copy files
    print(f"\n  Copying files...")
    n_train = copy_pairs_to_split(train_pairs, "train", output_dir)
    print(f"    ✅ Train: {n_train} files")

    n_val = copy_pairs_to_split(val_pairs, "val", output_dir)
    print(f"    ✅ Val:   {n_val} files")

    n_test = copy_pairs_to_split(test_pairs, "test", output_dir)
    print(f"    ✅ Test:  {n_test} files")

    # Generate data.yaml
    yaml_path = generate_data_yaml(output_dir, SPECIES_CLASSES)
    print(f"\n  ✓ data.yaml created: {yaml_path}")

    # Compute and save statistics
    stats = compute_statistics(output_dir, SPECIES_CLASSES)
    stats["split_ratios"] = {"train": train_r, "val": val_r, "test": test_r}
    stats["seed"] = args.seed
    stats["timestamp"] = datetime.now().isoformat()

    stats_path = Path(output_dir) / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n\n{'═'*60}")
    print(f"  DATASET ORGANIZATION COMPLETE")
    print(f"{'═'*60}")
    print(f"  Total images:  {stats['total_images']}")
    print(f"  Classes:       {stats['num_classes']}")
    print(f"  data.yaml:     {yaml_path}")
    print(f"  Stats:         {stats_path}")
    print()
    print(f"  Directory structure:")
    print(f"    {output_dir}/")
    print(f"    ├── data.yaml")
    print(f"    ├── train/images/ ({stats['splits'].get('train', {}).get('total', 0)} files)")
    print(f"    ├── train/labels/")
    print(f"    ├── val/images/   ({stats['splits'].get('val', {}).get('total', 0)} files)")
    print(f"    ├── val/labels/")
    print(f"    ├── test/images/  ({stats['splits'].get('test', {}).get('total', 0)} files)")
    print(f"    └── test/labels/")
    print(f"\n{'═'*60}")
    print(f"  Next steps:")
    print(f"    python scripts/train_yolo_detector.py")
    print(f"    python scripts/train_classifier.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
