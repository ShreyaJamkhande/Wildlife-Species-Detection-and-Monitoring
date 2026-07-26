"""
Script to download pre-trained models.
Downloads YOLOv8 models and other necessary weights.
"""

import urllib.request
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from utils import get_logger

logger = get_logger(__name__)


MODELS = {
    'yolov8n': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt',
    'yolov8s': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt',
    'yolov8m': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt',
    'yolov8l': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8l.pt',
    'yolov8x': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt',
}


def download_model(model_name: str, output_dir: str = 'data/models'):
    """
    Download pre-trained YOLO model.
    
    Args:
        model_name: Model name (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        output_dir: Directory to save model
    """
    if model_name not in MODELS:
        logger.error(f"Unknown model: {model_name}")
        logger.info(f"Available models: {list(MODELS.keys())}")
        return False
    
    url = MODELS[model_name]
    output_path = Path(output_dir) / f"{model_name}.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if output_path.exists():
        logger.info(f"Model already exists: {output_path}")
        return True
    
    logger.info(f"Downloading {model_name} from {url}")
    logger.info(f"Saving to: {output_path}")
    
    try:
        urllib.request.urlretrieve(url, output_path)
        logger.info(f"Successfully downloaded {model_name}")
        return True
    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        return False


def download_all_models():
    """Download all YOLO models."""
    logger.info("Downloading all YOLO models...")
    
    for model_name in MODELS:
        download_model(model_name)
    
    logger.info("All models downloaded")


if __name__ == "__main__":
    print("YOLO Model Downloader")
    print("=" * 40)
    print()
    print("Available models:")
    for i, model_name in enumerate(MODELS, 1):
        print(f"  {i}. {model_name}")
    print(f"  {len(MODELS) + 1}. Download all")
    print()
    
    choice = input("Enter choice: ").strip()
    
    if choice.isdigit():
        choice_num = int(choice)
        
        if 1 <= choice_num <= len(MODELS):
            model_name = list(MODELS.keys())[choice_num - 1]
            download_model(model_name)
        elif choice_num == len(MODELS) + 1:
            download_all_models()
        else:
            print("Invalid choice")
    else:
        print("Invalid choice")
