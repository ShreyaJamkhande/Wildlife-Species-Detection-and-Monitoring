"""
Image preprocessing module for wildlife monitoring system.
Handles lighting correction, noise reduction, and normalization.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2

from ..utils import get_logger

logger = get_logger(__name__)


class ImageProcessor:
    """
    Image preprocessing pipeline for wildlife detection.
    Based on camera-trap preprocessing techniques from research papers.
    """
    
    def __init__(
        self,
        clahe_enabled: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        denoise_enabled: bool = True,
        denoise_strength: int = 10,
        normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        """
        Initialize image processor.
        
        Args:
            clahe_enabled: Enable CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe_clip_limit: Threshold for contrast limiting
            clahe_tile_grid_size: Tile size for local adaptation
            denoise_enabled: Enable noise reduction
            denoise_strength: Strength of denoising filter
            normalize_mean: Mean values for normalization (ImageNet default)
            normalize_std: Standard deviation for normalization
        """
        self.clahe_enabled = clahe_enabled
        self.denoise_enabled = denoise_enabled
        self.denoise_strength = denoise_strength
        
        # CLAHE for lighting correction (applied to LAB color space)
        if clahe_enabled:
            self.clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_grid_size
            )
        
        self.normalize_mean = np.array(normalize_mean, dtype=np.float32)
        self.normalize_std = np.array(normalize_std, dtype=np.float32)
        
        logger.info("ImageProcessor initialized")
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE to improve contrast in low-light conditions.
        Particularly useful for night-time camera trap images.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Image with enhanced contrast
        """
        # Convert BGR to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Split channels
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L-channel
        l_clahe = self.clahe.apply(l)
        
        # Merge channels
        lab_clahe = cv2.merge([l_clahe, a, b])
        
        # Convert back to BGR
        result = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
        
        return result
    
    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising filter to reduce sensor noise.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Denoised image
        """
        # Use fastNlMeansDenoisingColored for color images
        result = cv2.fastNlMeansDenoisingColored(
            image,
            None,
            h=self.denoise_strength,
            hColor=self.denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21
        )
        return result
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image using ImageNet statistics.
        
        Args:
            image: Input image (BGR format, 0-255)
            
        Returns:
            Normalized image (RGB format, normalized)
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to float and scale to [0, 1]
        image_float = image_rgb.astype(np.float32) / 255.0
        
        # Normalize
        normalized = (image_float - self.normalize_mean) / self.normalize_std
        
        return normalized
    
    def preprocess(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Args:
            image: Input image (BGR format)
            target_size: Optional (width, height) to resize to
            
        Returns:
            Preprocessed image
        """
        result = image.copy()
        
        # 1. Resize if specified
        if target_size is not None:
            result = cv2.resize(result, target_size, interpolation=cv2.INTER_LINEAR)
        
        # 2. Apply CLAHE for lighting correction
        if self.clahe_enabled:
            result = self.apply_clahe(result)
        
        # 3. Denoise
        if self.denoise_enabled:
            result = self.denoise(result)
        
        return result
    
    def preprocess_for_detection(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int] = (640, 640)
    ) -> np.ndarray:
        """
        Preprocess image specifically for YOLO detection.
        
        Args:
            image: Input image (BGR format)
            target_size: Target size for detection model
            
        Returns:
            Preprocessed image (BGR, 0-255)
        """
        return self.preprocess(image, target_size)
    
    def preprocess_for_classification(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True
    ) -> np.ndarray:
        """
        Preprocess image for CNN classification.
        
        Args:
            image: Input image (BGR format)
            target_size: Target size for classification model
            normalize: Whether to normalize using ImageNet stats
            
        Returns:
            Preprocessed image (normalized if specified)
        """
        result = self.preprocess(image, target_size)
        
        if normalize:
            result = self.normalize(result)
        
        return result


class DataAugmentation:
    """
    Data augmentation pipeline for training.
    Based on augmentation strategies from wildlife detection papers.
    """
    
    def __init__(self, mode: str = 'train'):
        """
        Initialize augmentation pipeline.
        
        Args:
            mode: 'train' or 'val' - different augmentations for each
        """
        self.mode = mode
        
        if mode == 'train':
            self.transform = A.Compose([
                # Geometric transformations
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.2,
                    rotate_limit=15,
                    p=0.5
                ),
                
                # Color augmentations (important for varying lighting conditions)
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=20,
                    p=0.3
                ),
                
                # Weather/environmental effects
                A.OneOf([
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussianBlur(blur_limit=5, p=1.0),
                    A.MedianBlur(blur_limit=5, p=1.0),
                ], p=0.2),
                
                A.OneOf([
                    A.RandomRain(p=1.0),
                    A.RandomFog(p=1.0),
                    A.RandomSunFlare(p=1.0),
                ], p=0.1),
                
                # Noise
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                
                # Normalize
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            # Validation/test - only normalize
            self.transform = A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to image.
        
        Args:
            image: Input image (RGB format)
            
        Returns:
            Augmented image (tensor)
        """
        augmented = self.transform(image=image)
        return augmented['image']


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: int,
    fill_value: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize image while maintaining aspect ratio (letterboxing).
    Used for YOLO preprocessing.
    
    Args:
        image: Input image
        target_size: Target size (square)
        fill_value: Padding color
        
    Returns:
        Tuple of (resized_image, scale_factor, (pad_w, pad_h))
    """
    h, w = image.shape[:2]
    
    # Calculate scale to fit within target size
    scale = min(target_size / w, target_size / h)
    
    # Calculate new size
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded image
    padded = np.full((target_size, target_size, 3), fill_value, dtype=np.uint8)
    
    # Calculate padding offsets (center the image)
    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2
    
    # Place resized image in center
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    
    return padded, scale, (pad_w, pad_h)


if __name__ == "__main__":
    # Test preprocessing
    import matplotlib.pyplot as plt
    
    # Create synthetic test image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Initialize processor
    processor = ImageProcessor()
    
    # Test preprocessing
    processed = processor.preprocess_for_detection(test_image)
    
    print(f"Original shape: {test_image.shape}")
    print(f"Processed shape: {processed.shape}")
    
    logger.info("Preprocessing test completed successfully")
