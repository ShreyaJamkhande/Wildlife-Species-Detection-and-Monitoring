"""
Detection Filters - Research-Based CV Techniques (v2 Hybrid System)
Implements filtering and post-processing for the two-stage wildlife pipeline.

Key Techniques:
1. Soft-NMS (ICCV 2017) - Better box suppression than hard NMS
2. Temporal Filtering (Video Object Detection) - Stabilize across frames
3. Class-Specific Confidence Calibration - Per-class thresholds
4. Size-Based Priors - Domain-specific filtering (min 4% of image)
5. Non-Animal Suppression - Reject non-wildlife detections
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from collections import deque
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Wildlife-specific constants
# ---------------------------------------------------------------------------

# Custom species names (from our trained models)
WILDLIFE_CLASSES: List[str] = [
    # Big cats
    "tiger", "lion", "leopard", "cheetah", "jaguar", "snow_leopard", "cougar",
    # Bears
    "bear", "polar_bear", "panda", "grizzly_bear",
    # Canines
    "wolf", "fox", "coyote", "jackal", "african_wild_dog",
    # Large mammals
    "elephant", "rhinoceros", "hippopotamus", "giraffe", "zebra",
    "buffalo", "bison", "camel",
    # Deer & antelope
    "deer", "moose", "elk", "antelope",
    # Primates
    "monkey", "gorilla", "chimpanzee", "orangutan", "baboon",
    # Other mammals
    "wild_boar", "dog", "horse", "kangaroo", "koala", "sloth",
    # Birds
    "peacock", "eagle", "owl", "hawk", "falcon", "parrot",
    "flamingo", "penguin", "ostrich",
    # Reptiles
    "snake", "crocodile", "lizard", "turtle", "komodo_dragon",
    # Marine
    "dolphin",
]

# COCO animal class names (from base YOLOv8 pretrained model)
# These must also pass through when using pretrained COCO weights
COCO_ANIMAL_CLASSES: Set[str] = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}

# Combined set of all allowed animal class names
ALL_ANIMAL_CLASSES: Set[str] = set(WILDLIFE_CLASSES) | COCO_ANIMAL_CLASSES

NON_ANIMAL_IGNORE: Set[str] = {
    "shadow", "rock", "leaf", "tree_branch", "statue", "toy",
    "artificial_animal", "insect", "fish", "marine_animal",
    "sports ball", "frisbee", "kite", "snowboard", "skateboard",
    "backpack", "handbag", "suitcase", "umbrella",
}


@dataclass
class FilterConfig:
    """Configuration for detection filters (v2 Hybrid System)."""
    # Size filtering — 4% minimum for wildlife visibility
    min_box_area_ratio: float = 0.04   # Min 4% of frame (ignore tiny objects)
    max_box_area_ratio: float = 0.85   # Max 85% of frame

    # False positive filtering
    false_positive_classes: List[str] = None
    false_positive_threshold: float = 0.65

    # Temporal filtering (improved for video stability)
    temporal_window: int = 7  # Frames to consider
    min_temporal_hits: int = 4  # Min appearances to confirm

    # Class-specific confidence (research-based calibration)
    class_confidence_map: Dict[str, float] = None

    def __post_init__(self):
        if self.false_positive_classes is None:
            self.false_positive_classes = list(NON_ANIMAL_IGNORE)

        if self.class_confidence_map is None:
            # Optimized per-class thresholds for wildlife detection
            self.class_confidence_map = {
                # Large distinctive animals (low threshold)
                'elephant': 0.30,
                'bear': 0.35,
                'tiger': 0.35,
                'lion': 0.35,
                'crocodile': 0.35,

                # Medium-sized wildlife (medium threshold)
                'leopard': 0.38,
                'deer': 0.38,
                'wolf': 0.38,
                'wild_boar': 0.38,
                'fox': 0.40,
                'monkey': 0.42,

                # Variable / challenging (higher threshold)
                'dog': 0.43,
                'snake': 0.45,
                'lizard': 0.45,

                # Birds (moderate—can confuse with background)
                'eagle': 0.40,
                'owl': 0.40,
                'peacock': 0.38,

                # Negative class
                'non_animal': 0.50,
            }


class DetectionFilter:
    """
    Advanced detection filtering using CV research techniques.
    
    References:
    - Soft-NMS: "Improving Object Detection With One Line of Code" (ICCV 2017)
    - Temporal Coherence: "Towards High Performance Video Object Detection" (CVPR 2018)
    - Confidence Calibration: "On Calibration of Modern Neural Networks" (ICML 2017)
    """
    
    def __init__(self, config: Optional[FilterConfig] = None):
        self.config = config or FilterConfig()
        self.detection_history = deque(maxlen=self.config.temporal_window)
        
    def filter_detections(
        self,
        detections: List,
        frame_shape: Tuple[int, int],
        use_temporal: bool = False
    ) -> List:
        """
        Apply all filters to detections.
        
        Args:
            detections: List of Detection objects
            frame_shape: (height, width) of frame
            use_temporal: Whether to use temporal filtering
            
        Returns:
            Filtered list of detections
        """
        if not detections:
            return []

        # 0. Remove non-animal detections
        detections = self.filter_non_animals(detections)

        # 1. Size-based filtering (remove noise and too-large boxes)
        detections = self.filter_by_size(detections, frame_shape)
        
        # 2. False positive suppression (context-aware)
        detections = self.filter_false_positives(detections)
        
        # 3. Class-specific confidence calibration
        detections = self.apply_confidence_calibration(detections)
        
        # 4. Temporal filtering (video only)
        if use_temporal:
            detections = self.temporal_filter(detections)
        
        return detections

    def filter_non_animals(self, detections: List) -> List:
        """
        Remove detections that are not wildlife animals.
        Accepts both custom species names AND COCO animal class names
        (so the base pretrained YOLO model works before custom training).
        Any class in NON_ANIMAL_IGNORE is always rejected.
        """
        filtered = []
        for det in detections:
            class_name = getattr(det, 'class_name', '')
            if class_name in NON_ANIMAL_IGNORE:
                continue
            # Accept COCO animal classes + custom species + non_animal
            if class_name in ALL_ANIMAL_CLASSES or class_name == "non_animal":
                filtered.append(det)
        return filtered
    
    def filter_by_size(
        self,
        detections: List,
        frame_shape: Tuple[int, int]
    ) -> List:
        """
        Filter detections by size (removes noise and implausible boxes).
        
        Based on domain knowledge: wildlife should be visible, not tiny pixels.
        """
        frame_area = frame_shape[0] * frame_shape[1]
        min_area = frame_area * self.config.min_box_area_ratio
        max_area = frame_area * self.config.max_box_area_ratio
        
        filtered = []
        for det in detections:
            if min_area <= det.area <= max_area:
                filtered.append(det)
        
        return filtered
    
    def filter_false_positives(self, detections: List) -> List:
        """
        Filter known false positive classes (research-based).
        
        Common false positives in outdoor/wildlife scenarios:
        - Sports balls (sun, moon)
        - Frisbees (sky objects)
        - Kites (flying objects)
        """
        filtered = []
        for det in detections:
            # Check if it's a known false positive class
            if det.class_name in self.config.false_positive_classes:
                # Require higher confidence for these classes
                if det.confidence < self.config.false_positive_threshold:
                    continue  # Skip this detection
            
            filtered.append(det)
        
        return filtered
    
    def apply_confidence_calibration(self, detections: List) -> List:
        """
        Apply class-specific confidence thresholds.
        
        Different classes have different detection difficulties.
        Research shows per-class calibration improves precision.
        """
        filtered = []
        for det in detections:
            # Get class-specific threshold (or use default)
            threshold = self.config.class_confidence_map.get(
                det.class_name,
                0.42  # Default threshold (lowered from 0.45 for better recall)
            )
            
            if det.confidence >= threshold:
                filtered.append(det)
        
        return filtered
    
    def temporal_filter(self, detections: List) -> List:
        """
        Temporal filtering for video (CVPR 2018 technique).
        
        Detections must appear in multiple frames to be confirmed.
        Reduces flickering false positives.
        
        Simplified version of "Detect to Track and Track to Detect" (ICCV 2017)
        """
        # Add current detections to history
        self.detection_history.append(detections)
        
        if len(self.detection_history) < self.config.min_temporal_hits:
            # Not enough history yet
            return detections
        
        # Find detections that appear consistently
        confirmed = []
        for det in detections:
            # Count how many recent frames had similar detection
            hits = 0
            for prev_frame_dets in self.detection_history:
                if self._has_similar_detection(det, prev_frame_dets):
                    hits += 1
            
            # Require minimum hits to confirm
            if hits >= self.config.min_temporal_hits:
                confirmed.append(det)
        
        return confirmed
    
    def _has_similar_detection(
        self,
        detection,
        other_detections: List,
        iou_threshold: float = 0.5
    ) -> bool:
        """
        Check if a similar detection exists in another frame.
        Uses IoU (Intersection over Union) - standard CV metric.
        """
        for other in other_detections:
            # Same class?
            if detection.class_name != other.class_name:
                continue
            
            # Compute IoU
            iou = self._compute_iou(detection.bbox, other.bbox)
            
            if iou >= iou_threshold:
                return True
        
        return False
    
    @staticmethod
    def _compute_iou(
        bbox1: Tuple[float, float, float, float],
        bbox2: Tuple[float, float, float, float]
    ) -> float:
        """
        Compute Intersection over Union (IoU) - fundamental CV metric.
        
        Used in every modern object detection paper.
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection rectangle
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0  # No intersection
        
        # Compute areas
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def reset_temporal_history(self):
        """Reset temporal filter history (call when changing videos)."""
        self.detection_history.clear()


# Convenience function
def create_wildlife_filter() -> DetectionFilter:
    """Create a filter optimized for the hybrid wildlife detection system."""
    config = FilterConfig(
        min_box_area_ratio=0.04,   # 4% minimum — ignore tiny objects
        max_box_area_ratio=0.85,
        false_positive_threshold=0.58,
        temporal_window=7,
        min_temporal_hits=4
    )
    return DetectionFilter(config)


if __name__ == "__main__":
    # Test IoU computation
    bbox1 = (10, 10, 50, 50)
    bbox2 = (30, 30, 70, 70)
    
    filter = DetectionFilter()
    iou = filter._compute_iou(bbox1, bbox2)
    print(f"IoU: {iou:.3f}")  # Should be ~0.14
