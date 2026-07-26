"""
ROI Enhancer — Improved Crop Extraction Before Classification

Transforms raw YOLO detection bounding boxes into high-quality
classification-ready inputs:

  1. Expand bbox by 15% (captures more context, clamped to frame)
  2. Crop from original frame
  3. Apply CLAHE contrast normalization
  4. Resize to 384×384
  5. Center-crop to 384×384
  6. Normalize using ImageNet statistics
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from typing import Tuple

from ..utils import get_logger

logger = get_logger(__name__)


class ROIEnhancer:
    """
    Enhances YOLO detection crops for downstream species classification.

    Produces a 384×384 normalized tensor ready for the ensemble classifier.
    """

    def __init__(
        self,
        expand_ratio: float = 0.15,
        output_size: int = 384,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: Tuple[int, int] = (8, 8),
        imagenet_mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        imagenet_std: Tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        """
        Args:
            expand_ratio: fraction to expand bbox on each side (0.15 = 15%)
            output_size: final spatial resolution (square)
            clahe_clip_limit: CLAHE contrast limit
            clahe_tile_grid: CLAHE tile grid size
            imagenet_mean: ImageNet channel means
            imagenet_std: ImageNet channel stds
        """
        self.expand_ratio = expand_ratio
        self.output_size = output_size

        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid
        )

        self.tensor_transform = T.Compose([
            T.ToPILImage(),
            T.Resize(output_size + 32),          # slight oversize for center crop
            T.CenterCrop(output_size),
            T.ToTensor(),
            T.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

        logger.info(
            f"ROIEnhancer: expand={expand_ratio:.0%}, "
            f"output={output_size}×{output_size}"
        )

    def expand_bbox(
        self,
        bbox: Tuple[float, float, float, float],
        frame_h: int,
        frame_w: int,
    ) -> Tuple[int, int, int, int]:
        """
        Expand bounding box by `expand_ratio` on each side, clamped to frame.

        Args:
            bbox: (x1, y1, x2, y2) in pixel coords
            frame_h: frame height
            frame_w: frame width

        Returns:
            (x1, y1, x2, y2) expanded and clamped
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        dx = w * self.expand_ratio
        dy = h * self.expand_ratio

        x1 = max(0, int(x1 - dx))
        y1 = max(0, int(y1 - dy))
        x2 = min(frame_w, int(x2 + dx))
        y2 = min(frame_h, int(y2 + dy))

        return x1, y1, x2, y2

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE contrast enhancement in LAB color space.

        Args:
            image: BGR image

        Returns:
            Contrast-enhanced BGR image
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enhanced = self.clahe.apply(l_ch)
        enhanced = cv2.merge([l_enhanced, a_ch, b_ch])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def enhance(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> torch.Tensor:
        """
        Full enhancement pipeline: expand → crop → CLAHE → resize → normalize.

        Args:
            frame: full video/image frame (BGR, H×W×3)
            bbox: YOLO bounding box (x1, y1, x2, y2)

        Returns:
            (1, 3, output_size, output_size) normalised tensor
        """
        h, w = frame.shape[:2]

        # 1. Expand bbox
        x1, y1, x2, y2 = self.expand_bbox(bbox, h, w)

        # 2. Crop
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            # Fallback: return a blank tensor
            logger.warning(f"Empty crop from bbox {bbox} on frame ({h}×{w})")
            return torch.zeros(1, 3, self.output_size, self.output_size)

        # 3. CLAHE contrast normalization
        crop = self.apply_clahe(crop)

        # 4. Convert BGR → RGB
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        # 5. Resize + center crop + normalize → tensor
        tensor = self.tensor_transform(crop_rgb)

        return tensor.unsqueeze(0)  # (1, 3, H, W)

    def enhance_batch(
        self,
        frame: np.ndarray,
        bboxes: list,
    ) -> torch.Tensor:
        """
        Enhance multiple ROIs from the same frame as a batch.

        Args:
            frame: full frame (BGR)
            bboxes: list of (x1,y1,x2,y2) tuples

        Returns:
            (N, 3, output_size, output_size) tensor
        """
        if not bboxes:
            return torch.zeros(0, 3, self.output_size, self.output_size)

        tensors = [self.enhance(frame, bbox) for bbox in bboxes]
        return torch.cat(tensors, dim=0)

    def enhance_numpy(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> np.ndarray:
        """
        Enhancement returning a NumPy array (RGB, 0-255) instead of tensor.
        Useful for visualization or non-PyTorch consumers.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.expand_bbox(bbox, h, w)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return np.zeros((self.output_size, self.output_size, 3), dtype=np.uint8)

        crop = self.apply_clahe(crop)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(crop_rgb, (self.output_size, self.output_size))
        return resized
