"""
Kaggle Wildlife Dataset Downloader & Merger
Downloads animal datasets from Kaggle using Python API, extracts them,
and merges into Wildlife_Demo_Dataset organized by species.

Usage:
    SET KAGGLE_API_TOKEN=KGAT_xxxxx
    python scripts/download_kaggle_datasets.py
"""

import os
import shutil
import zipfile
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_DATASET = r"C:\Users\Shantanu Vasagadekar\Desktop\wildlife cv project\Wildlife_Demo_Dataset"
DOWNLOAD_FOLDER = r"C:\Users\Shantanu Vasagadekar\Desktop\wildlife cv project\kaggle_downloads"

DATASETS = [
    "alessiocorrado99/animals10",
    "iamsouravbanerjee/animal-image-dataset-90-different-animals",
    "biancaferreira/african-wildlife",
    "imsparsh/animal-faces",
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# ---------------------------------------------------------------------------
# Download using Kaggle Python API
# ---------------------------------------------------------------------------

def download_datasets():
    """Download all datasets using Kaggle Python API."""
    os.makedirs(DOWNLOAD_FOLDER, exist_ok=True)

    # Import and authenticate
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    print("  [OK] Kaggle authenticated successfully")
    print()

    print("=" * 60)
    print("  STEP 1: Downloading Kaggle Datasets")
    print("=" * 60)
    print()

    for i, dataset in enumerate(DATASETS, 1):
        owner, name = dataset.split("/")
        print(f"  [{i}/{len(DATASETS)}] {dataset}")

        # Check if zip already exists
        zip_path = os.path.join(DOWNLOAD_FOLDER, f"{name}.zip")
        extract_dir = os.path.join(DOWNLOAD_FOLDER, name)

        if os.path.exists(zip_path) or (os.path.exists(extract_dir) and os.listdir(extract_dir)):
            print(f"    [SKIP] Already downloaded")
            continue

        try:
            print(f"    Downloading...", end="", flush=True)
            api.dataset_download_files(dataset, path=DOWNLOAD_FOLDER, unzip=False)
            print(f" [OK]")
        except Exception as e:
            print(f" [FAIL] {e}")

    print()


def extract_datasets():
    """Extract all downloaded zip files."""
    print("=" * 60)
    print("  STEP 2: Extracting Datasets")
    print("=" * 60)
    print()

    for file in os.listdir(DOWNLOAD_FOLDER):
        if not file.endswith(".zip"):
            continue

        zip_path = os.path.join(DOWNLOAD_FOLDER, file)
        extract_dir = os.path.join(DOWNLOAD_FOLDER, file.replace(".zip", ""))

        if os.path.exists(extract_dir) and os.listdir(extract_dir):
            print(f"  [SKIP] Already extracted: {file}")
            continue

        print(f"  Extracting: {file}...", end="", flush=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            print(" [OK]")
        except Exception as e:
            print(f" [FAIL] {e}")

    print()


def merge_datasets():
    """Merge all extracted images into the target dataset folder."""
    os.makedirs(TARGET_DATASET, exist_ok=True)

    print("=" * 60)
    print("  STEP 3: Merging into Wildlife_Demo_Dataset")
    print("=" * 60)
    print()

    total_copied = 0
    total_skipped = 0
    species_counts = {}

    # Folder names to skip (generic, not species names)
    skip_names = {
        "kaggle_downloads", "images", "data", "raw",
        "train", "test", "val", "validation",
        "animals10", "animal-image-dataset-90-different-animals",
        "african-wildlife", "animal-faces",
        "", ".", "..",
    }

    for root, dirs, files in os.walk(DOWNLOAD_FOLDER):
        for file in files:
            if not file.lower().endswith(IMAGE_EXTENSIONS):
                continue

            # Use parent folder name as class/species name
            class_name = os.path.basename(root)

            if class_name.lower() in skip_names:
                continue

            clean_name = class_name.strip()
            if not clean_name:
                continue

            # Create species folder in target
            class_folder = os.path.join(TARGET_DATASET, clean_name)
            os.makedirs(class_folder, exist_ok=True)

            src = os.path.join(root, file)
            dst = os.path.join(class_folder, file)

            # Handle duplicate filenames
            if os.path.exists(dst):
                name_part, ext = os.path.splitext(file)
                counter = 1
                while os.path.exists(dst):
                    dst = os.path.join(class_folder, f"{name_part}_{counter}{ext}")
                    counter += 1

            try:
                shutil.copy2(src, dst)
                total_copied += 1
                species_counts[clean_name] = species_counts.get(clean_name, 0) + 1

                if total_copied % 1000 == 0:
                    print(f"    Copied {total_copied} images so far...")
            except Exception:
                total_skipped += 1

    print(f"\n  [DONE] Merge complete!")
    print(f"  Total images copied:   {total_copied}")
    print(f"  Total skipped:         {total_skipped}")
    print(f"  Total species/classes: {len(species_counts)}")
    print()

    # Print species breakdown (sorted by count descending)
    print("  Species breakdown:")
    print(f"  {'-'*50}")
    for species in sorted(species_counts.keys()):
        count = species_counts[species]
        print(f"    {species:30s}: {count:5d} images")

    print(f"\n  {'='*50}")
    print(f"  Dataset: {TARGET_DATASET}")
    print(f"  {'='*50}")

    return total_copied, species_counts


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print()
    print("  Wildlife Dataset Builder (Kaggle)")
    print("  " + "-" * 40)
    print(f"  Target: {TARGET_DATASET}")
    print(f"  Datasets: {len(DATASETS)}")
    print()

    # Step 1: Download
    download_datasets()

    # Step 2: Extract
    extract_datasets()

    # Step 3: Merge
    total_images, species = merge_datasets()

    # Final summary
    print()
    print("=" * 60)
    print("  ALL DONE!")
    print("=" * 60)
    print(f"  {total_images} images across {len(species)} species")
    print(f"  Location: {TARGET_DATASET}")
    print()


if __name__ == "__main__":
    main()
