"""
Wildlife Dataset Downloader and Manager
Downloads sample wildlife images and provides access to major datasets.
"""

import urllib.request
import json
import os
from pathlib import Path
import zipfile
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_logger

logger = get_logger(__name__)


# Sample wildlife image URLs (royalty-free from Unsplash/Pexels)
SAMPLE_IMAGES = {
    'deer': [
        'https://images.unsplash.com/photo-1551034541-8f7e9f4d0b8d?w=800',
        'https://images.unsplash.com/photo-1573920111312-04f1b25c6b85?w=800',
    ],
    'fox': [
        'https://images.unsplash.com/photo-1474511320723-9a56873867b5?w=800',
        'https://images.unsplash.com/photo-1564349683136-77e08dba1ef7?w=800',
    ],
    'bear': [
        'https://images.unsplash.com/photo-1589656966895-2f33e7653819?w=800',
        'https://images.unsplash.com/photo-1530595467537-0b5996c41f2d?w=800',
    ],
    'elephant': [
        'https://images.unsplash.com/photo-1564760055775-d63b17a55c44?w=800',
        'https://images.unsplash.com/photo-1551620192-4edb4f5c6e5d?w=800',
    ],
    'lion': [
        'https://images.unsplash.com/photo-1551969014-7d2c4cddf0b6?w=800',
        'https://images.unsplash.com/photo-1546182990-dffeafbe841d?w=800',
    ],
    'tiger': [
        'https://images.unsplash.com/photo-1551969014-7d2c4cddf0b6?w=800',
        'https://images.unsplash.com/photo-1516728778615-2d590ea1855e?w=800',
    ],
    'zebra': [
        'https://images.unsplash.com/photo-1551181835-b8092a6d6c66?w=800',
        'https://images.unsplash.com/photo-1564760055775-d63b17a55c44?w=800',
    ],
    'giraffe': [
        'https://images.unsplash.com/photo-1547471080-7cc2caa01a7e?w=800',
        'https://images.unsplash.com/photo-1534567110243-f94c96631548?w=800',
    ],
}


# Major wildlife datasets information
WILDLIFE_DATASETS = {
    'snapshot_serengeti': {
        'name': 'Snapshot Serengeti',
        'description': '225,000+ camera trap images, 48 species',
        'size': '~30 GB',
        'url': 'https://lila.science/datasets/snapshot-serengeti',
        'species_count': 48,
        'format': 'COCO JSON',
        'license': 'Community Data License Agreement',
    },
    'inaturalist': {
        'name': 'iNaturalist 2021',
        'description': '2.7M+ images, 10,000 species',
        'size': '~500 GB',
        'url': 'https://github.com/visipedia/inat_comp',
        'species_count': 10000,
        'format': 'COCO JSON',
        'license': 'Various (mostly CC)',
    },
    'wcs_camera_traps': {
        'name': 'WCS Camera Traps',
        'description': 'Wildlife Conservation Society camera trap dataset',
        'size': '~20 GB',
        'url': 'https://lila.science/datasets/wcscameratraps',
        'species_count': 20,
        'format': 'COCO JSON',
        'license': 'CDLA-Permissive',
    },
    'caltech_camera_traps': {
        'name': 'Caltech Camera Traps',
        'description': '250,000+ images from Southwestern US',
        'size': '~50 GB',
        'url': 'https://lila.science/datasets/caltech-camera-traps',
        'species_count': 21,
        'format': 'COCO JSON',
        'license': 'CDLA-Permissive',
    },
}


def download_sample_images(output_dir: str = 'data/raw/samples', species: list = None):
    """
    Download sample wildlife images for testing.
    
    Args:
        output_dir: Directory to save images
        species: List of species to download (None = all)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    species_to_download = species if species else SAMPLE_IMAGES.keys()
    
    print(f"\n{'='*60}")
    print(f"Downloading Sample Wildlife Images")
    print(f"{'='*60}\n")
    
    for animal in species_to_download:
        if animal not in SAMPLE_IMAGES:
            logger.warning(f"Unknown species: {animal}")
            continue
        
        animal_dir = output_path / animal
        animal_dir.mkdir(exist_ok=True)
        
        print(f"📥 Downloading {animal.title()} images...")
        
        for idx, url in enumerate(SAMPLE_IMAGES[animal], 1):
            try:
                filename = f"{animal}_{idx}.jpg"
                filepath = animal_dir / filename
                
                if filepath.exists():
                    print(f"  ✓ {filename} (already exists)")
                    continue
                
                # Download image
                urllib.request.urlretrieve(url, filepath)
                print(f"  ✓ {filename}")
                
            except Exception as e:
                print(f"  ✗ Failed to download {filename}: {e}")
    
    print(f"\n✅ Sample images downloaded to: {output_path}")
    print(f"   Total species: {len(species_to_download)}")


def show_dataset_info():
    """Display information about major wildlife datasets."""
    print(f"\n{'='*60}")
    print(f"Major Wildlife Datasets for Training")
    print(f"{'='*60}\n")
    
    for key, dataset in WILDLIFE_DATASETS.items():
        print(f"📊 {dataset['name']}")
        print(f"   Description: {dataset['description']}")
        print(f"   Species: {dataset['species_count']}")
        print(f"   Size: {dataset['size']}")
        print(f"   Format: {dataset['format']}")
        print(f"   URL: {dataset['url']}")
        print(f"   License: {dataset['license']}")
        print()
    
    print("💡 To download these datasets:")
    print("   1. Visit the URLs above")
    print("   2. Register (if required)")
    print("   3. Download and extract to data/datasets/")
    print()


def create_dataset_structure():
    """Create proper dataset directory structure."""
    base_path = Path('data/datasets')
    
    dirs = [
        'train/images',
        'train/labels',
        'val/images',
        'val/labels',
        'test/images',
        'test/labels',
    ]
    
    for dir_name in dirs:
        dir_path = base_path / dir_name
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create dataset info file
    info_file = base_path / 'dataset_info.yaml'
    info_content = """# Wildlife Dataset Configuration
# Edit this file to match your dataset

dataset:
  name: wildlife_custom
  version: 1.0
  
classes:
  - Deer
  - Fox
  - Bear
  - Wolf
  - Elk
  - Lion
  - Tiger
  - Elephant
  - Zebra
  - Giraffe
  
splits:
  train: 70%
  val: 15%
  test: 15%
  
paths:
  train: data/datasets/train
  val: data/datasets/val
  test: data/datasets/test
"""
    
    if not info_file.exists():
        with open(info_file, 'w') as f:
            f.write(info_content)
    
    print(f"\n✅ Dataset structure created:")
    print(f"   {base_path}/")
    print(f"   ├── train/ (images + labels)")
    print(f"   ├── val/ (images + labels)")
    print(f"   └── test/ (images + labels)")
    print(f"\n📝 Configuration: {info_file}")


def download_test_video():
    """Download a sample wildlife video for testing."""
    print("\n📹 Sample Wildlife Videos:")
    print("   Due to size constraints, please download manually:")
    print()
    print("   1. Pexels (Free): https://www.pexels.com/search/videos/wildlife/")
    print("   2. Pixabay (Free): https://pixabay.com/videos/search/wildlife/")
    print("   3. Unsplash (Free): https://unsplash.com/s/videos/wildlife")
    print()
    print("   Save videos to: data/raw/videos/")
    print()


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   Wildlife Dataset Manager                              ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print("Choose an option:")
    print("1. Download sample images (quick test)")
    print("2. Show major dataset information")
    print("3. Create dataset directory structure")
    print("4. Show video download links")
    print("5. Do all of the above")
    print()
    
    choice = input("Enter choice (1-5): ").strip()
    
    if choice == '1':
        download_sample_images()
    
    elif choice == '2':
        show_dataset_info()
    
    elif choice == '3':
        create_dataset_structure()
    
    elif choice == '4':
        download_test_video()
    
    elif choice == '5':
        download_sample_images()
        create_dataset_structure()
        show_dataset_info()
        download_test_video()
    
    else:
        print("Invalid choice")
    
    print("\n✨ Done!")
    print("\n💡 Next steps:")
    print("   - Use sample images: python scripts/demo_detection.py")
    print("   - Train on custom data: Download datasets and run training")
    print("   - Test with GUI: python run_gui.py")
