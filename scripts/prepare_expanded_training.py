"""
Prepare Expanded Wildlife Dataset for Training
Renames Italian folders, auto-discovers all species, splits into
train/val/test sets with stratified sampling.

Usage:
    python scripts/prepare_expanded_training.py
    python scripts/prepare_expanded_training.py --ratio 0.8 0.1 0.1
"""

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime

import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ---------------------------------------------------------------------------
# Italian → English renaming map (from animals10 Kaggle dataset)
# ---------------------------------------------------------------------------

RENAME_MAP = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Step 1: Rename Italian folders
# ---------------------------------------------------------------------------

def rename_italian_folders(dataset_dir):
    """Rename Italian folder names to English."""
    renamed = []
    dataset_path = Path(dataset_dir)

    for old_name, new_name in RENAME_MAP.items():
        old_dir = dataset_path / old_name
        new_dir = dataset_path / new_name

        if not old_dir.exists():
            continue

        if new_dir.exists():
            # Merge into existing folder
            print(f"  Merging: {old_name} -> {new_name} (folder exists)")
            count = 0
            for img in old_dir.iterdir():
                if img.suffix.lower() in IMAGE_EXTENSIONS:
                    dst = new_dir / img.name
                    if dst.exists():
                        dst = new_dir / f"{old_name}_{img.name}"
                    shutil.move(str(img), str(dst))
                    count += 1
            # Remove empty folder
            try:
                old_dir.rmdir()
            except OSError:
                shutil.rmtree(str(old_dir), ignore_errors=True)
            renamed.append((old_name, new_name, count))
        else:
            # Simple rename
            print(f"  Renaming: {old_name} -> {new_name}")
            old_dir.rename(new_dir)
            count = len(list(new_dir.glob("*")))
            renamed.append((old_name, new_name, count))

    return renamed


# ---------------------------------------------------------------------------
# Step 2: Discover species and split
# ---------------------------------------------------------------------------

def discover_species(dataset_dir):
    """Auto-discover all species from folder structure."""
    dataset_path = Path(dataset_dir)
    species = {}

    for species_dir in sorted(dataset_path.iterdir()):
        if not species_dir.is_dir():
            continue
        if species_dir.name.startswith("."):
            continue

        images = [
            f for f in species_dir.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if len(images) >= 5:  # Minimum 5 images to include
            species[species_dir.name] = images

    return species


def stratified_split(species_images, train_ratio=0.70, val_ratio=0.15,
                      test_ratio=0.15, seed=42):
    """Split images per species into train/val/test maintaining distribution."""
    random.seed(seed)

    splits = {"train": [], "val": [], "test": []}

    for species_name, images in species_images.items():
        random.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_test = 0
            n_val = n - n_train

        for img in images[:n_train]:
            splits["train"].append((img, species_name))
        for img in images[n_train:n_train + n_val]:
            splits["val"].append((img, species_name))
        for img in images[n_train + n_val:]:
            splits["test"].append((img, species_name))

    return splits


def copy_split_files(splits, output_dir):
    """Copy images into train/val/test folder structure."""
    output_path = Path(output_dir)
    stats = {}

    for split_name, items in splits.items():
        split_dir = output_path / split_name
        class_counts = Counter()

        for img_path, species_name in items:
            species_dir = split_dir / species_name
            species_dir.mkdir(parents=True, exist_ok=True)

            dst = species_dir / img_path.name
            if dst.exists():
                stem = img_path.stem
                suffix = img_path.suffix
                counter = 1
                while dst.exists():
                    dst = species_dir / f"{stem}_{counter}{suffix}"
                    counter += 1

            shutil.copy2(str(img_path), str(dst))
            class_counts[species_name] += 1

        total = sum(class_counts.values())
        stats[split_name] = {"total": total, "per_class": dict(class_counts)}
        print(f"  {split_name:6s}: {total:6d} images across {len(class_counts)} species")

    return stats


def generate_data_yaml(output_dir, class_names):
    """Generate data.yaml for YOLO compatibility."""
    output_path = Path(output_dir).resolve()
    data = {
        "path": str(output_path),
        "train": str(output_path / "train"),
        "val": str(output_path / "val"),
        "test": str(output_path / "test"),
        "nc": len(class_names),
        "names": class_names,
    }
    yaml_path = output_path / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    return yaml_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare Expanded Wildlife Dataset")
    parser.add_argument("--input", type=str, default=None,
                        help="Source dataset (default: Wildlife_Demo_Dataset)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: data/datasets_expanded)")
    parser.add_argument("--ratio", nargs=3, type=float,
                        default=[0.70, 0.15, 0.15],
                        help="Train/val/test split (default: 0.70 0.15 0.15)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-images", type=int, default=5,
                        help="Min images per species to include (default: 5)")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing output before starting")
    args = parser.parse_args()

    input_dir = args.input or str(project_root / "Wildlife_Demo_Dataset")
    output_dir = args.output or str(project_root / "data" / "datasets_expanded")
    train_r, val_r, test_r = args.ratio

    print("=" * 60)
    print("  Prepare Expanded Wildlife Dataset for Training")
    print("=" * 60)
    print()
    print(f"  Source:   {input_dir}")
    print(f"  Output:   {output_dir}")
    print(f"  Split:    train={train_r} val={val_r} test={test_r}")
    print(f"  Seed:     {args.seed}")
    print()

    # Clean if requested
    if args.clean and Path(output_dir).exists():
        print("  Cleaning existing output...")
        shutil.rmtree(output_dir)

    # Step 1: Rename Italian folders
    print("  STEP 1: Renaming Italian folders")
    print("  " + "-" * 40)
    renamed = rename_italian_folders(input_dir)
    if renamed:
        for old, new, count in renamed:
            print(f"    {old} -> {new} ({count} images)")
    else:
        print("    No Italian folders found (already renamed or not present)")
    print()

    # Step 2: Discover species
    print("  STEP 2: Discovering species")
    print("  " + "-" * 40)
    species_images = discover_species(input_dir)
    total_images = sum(len(imgs) for imgs in species_images.values())
    print(f"  Found {len(species_images)} species with {total_images} images")
    print()

    # Show top 20 largest
    sorted_species = sorted(species_images.items(), key=lambda x: len(x[1]), reverse=True)
    print("  Top 20 species by image count:")
    for name, imgs in sorted_species[:20]:
        print(f"    {name:30s}: {len(imgs):5d}")
    if len(sorted_species) > 20:
        print(f"    ... and {len(sorted_species) - 20} more species")
    print()

    # Step 3: Split
    print("  STEP 3: Splitting dataset")
    print("  " + "-" * 40)
    splits = stratified_split(species_images, train_r, val_r, test_r, args.seed)

    # Step 4: Copy files
    print("  STEP 4: Copying files to output")
    print("  " + "-" * 40)
    stats = copy_split_files(splits, output_dir)

    # Step 5: Generate data.yaml
    class_names = sorted(species_images.keys())

    yaml_path = generate_data_yaml(output_dir, class_names)
    print(f"\n  data.yaml created: {yaml_path}")

    # Save class list for training reference
    classes_file = Path(output_dir) / "classes.txt"
    with open(classes_file, "w") as f:
        for i, name in enumerate(class_names):
            f.write(f"{i}: {name}\n")

    # Save full stats
    full_stats = {
        "total_species": len(class_names),
        "total_images": total_images,
        "classes": class_names,
        "split_ratios": {"train": train_r, "val": val_r, "test": test_r},
        "splits": stats,
        "seed": args.seed,
        "timestamp": datetime.now().isoformat(),
    }
    stats_path = Path(output_dir) / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(full_stats, f, indent=2)

    # Final summary
    print()
    print("=" * 60)
    print("  DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"  Species:  {len(class_names)}")
    print(f"  Images:   {total_images}")
    for split_name, split_stats in stats.items():
        print(f"  {split_name:8s}: {split_stats['total']} images")
    print(f"  Output:   {output_dir}")
    print(f"  Classes:  {classes_file}")
    print(f"  Stats:    {stats_path}")
    print()
    print("  Next: python scripts/train_expanded_classifier.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
