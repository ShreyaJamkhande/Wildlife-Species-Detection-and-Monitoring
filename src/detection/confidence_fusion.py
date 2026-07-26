"""
Confidence Fusion Module — Two-Stage Wildlife Detection System
Combines YOLO detection confidence with EfficientNet-B4 classification
confidence using weighted fusion for more reliable species identification.

Formula:  FinalScore = α × ClassifierConf + β × YOLOConf
Default:  α = 0.6,  β = 0.4

If fused confidence < threshold → label = UNKNOWN_ANIMAL
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


UNKNOWN_LABEL = "UNKNOWN_ANIMAL"


@dataclass
class FusedDetection:
    """A single fused detection result."""
    species: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    reason: str
    yolo_confidence: float
    classifier_confidence: float

    def to_dict(self) -> Dict:
        return {
            "Species": self.species,
            "Confidence": f"{self.confidence * 100:.1f}%",
            "BoundingBox": f"{self.bbox[0]},{self.bbox[1]},{self.bbox[2]},{self.bbox[3]}",
            "Reason": self.reason,
        }

    def __str__(self) -> str:
        return (
            f"Species: {self.species}\n"
            f"Confidence: {self.confidence * 100:.1f}%\n"
            f"BoundingBox: {self.bbox[0]},{self.bbox[1]},{self.bbox[2]},{self.bbox[3]}\n"
            f"Reason: {self.reason}"
        )


class ConfidenceFusion:
    """
    Weighted confidence fusion between YOLO detector and species classifier.

    The two-stage pipeline works as follows:
      1. YOLOv8L detects bounding boxes with a rough class confidence.
      2. EfficientNet-B4 classifies the cropped region into a specific species.
      3. This module fuses both confidence scores into a final decision.

    Args:
        classifier_weight: Weight for classifier confidence (default: 0.6)
        yolo_weight:       Weight for YOLO confidence     (default: 0.4)
        min_fused_conf:    Minimum fused confidence to accept detection (default: 0.45)
        config_path:       Optional path to detection_rules.yaml to load weights
    """

    def __init__(
        self,
        classifier_weight: float = 0.6,
        yolo_weight: float = 0.4,
        min_fused_conf: float = 0.45,
        config_path: Optional[str] = None,
    ):
        if config_path:
            self._load_from_config(config_path)
        else:
            self.classifier_weight = classifier_weight
            self.yolo_weight = yolo_weight
            self.min_fused_conf = min_fused_conf

        # Normalize weights to sum to 1.0
        total = self.classifier_weight + self.yolo_weight
        self.classifier_weight /= total
        self.yolo_weight /= total

    def _load_from_config(self, config_path: str):
        """Load fusion weights from detection_rules.yaml."""
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            fusion = config.get("confidence_fusion", {})
            self.classifier_weight = fusion.get("classifier_weight", 0.6)
            self.yolo_weight = fusion.get("yolo_weight", 0.4)
            self.min_fused_conf = fusion.get("min_fused_confidence", 0.45)
        except Exception:
            self.classifier_weight = 0.6
            self.yolo_weight = 0.4
            self.min_fused_conf = 0.45

    def fuse(
        self,
        classifier_conf: float,
        yolo_conf: float,
    ) -> float:
        """
        Compute fused confidence score.

        Args:
            classifier_conf: EfficientNet-B4 classification confidence (0-1)
            yolo_conf:       YOLOv8L detection confidence (0-1)

        Returns:
            Fused confidence score (0-1)
        """
        return (
            self.classifier_weight * classifier_conf
            + self.yolo_weight * yolo_conf
        )

    def decide(
        self,
        species: str,
        classifier_conf: float,
        yolo_conf: float,
        bbox: Tuple[int, int, int, int],
        reason: str = "",
    ) -> FusedDetection:
        """
        Make a final detection decision using confidence fusion.

        Args:
            species:         Predicted species name
            classifier_conf: EfficientNet-B4 confidence (0-1)
            yolo_conf:       YOLOv8L detection confidence (0-1)
            bbox:            Bounding box (x1, y1, x2, y2)
            reason:          Visual feature reasoning string

        Returns:
            FusedDetection with species (or UNKNOWN_ANIMAL if below threshold)
        """
        fused = self.fuse(classifier_conf, yolo_conf)

        if fused < self.min_fused_conf:
            return FusedDetection(
                species=UNKNOWN_LABEL,
                confidence=fused,
                bbox=bbox,
                reason=f"Low confidence ({fused*100:.1f}%) — insufficient features for identification",
                yolo_confidence=yolo_conf,
                classifier_confidence=classifier_conf,
            )

        return FusedDetection(
            species=species,
            confidence=fused,
            bbox=bbox,
            reason=reason,
            yolo_confidence=yolo_conf,
            classifier_confidence=classifier_conf,
        )

    def fuse_batch(
        self,
        detections: List[Dict],
    ) -> List[FusedDetection]:
        """
        Fuse a batch of detections. Each dict should have:
          species, classifier_conf, yolo_conf, bbox, reason
        """
        results = []
        for det in detections:
            result = self.decide(
                species=det["species"],
                classifier_conf=det["classifier_conf"],
                yolo_conf=det["yolo_conf"],
                bbox=det["bbox"],
                reason=det.get("reason", ""),
            )
            results.append(result)
        return results


def create_confidence_fusion(config_dir: Optional[str] = None) -> ConfidenceFusion:
    """
    Create a ConfidenceFusion instance, optionally loading from config.

    Args:
        config_dir: Path to configs directory (looks for detection_rules.yaml)
    """
    if config_dir:
        config_path = Path(config_dir) / "detection_rules.yaml"
        if config_path.exists():
            return ConfidenceFusion(config_path=str(config_path))

    return ConfidenceFusion()


if __name__ == "__main__":
    # ─── Quick test ───────────────────────────────────────────
    fusion = ConfidenceFusion()

    # Example: YOLO=80%, Classifier=95%
    score = fusion.fuse(0.95, 0.80)
    print(f"Fused score: {score:.3f}")  # 0.6*0.95 + 0.4*0.80 = 0.89
    assert abs(score - 0.89) < 0.01, f"Expected ~0.89, got {score}"

    # Example: Low confidence → UNKNOWN_ANIMAL
    result = fusion.decide("tiger", 0.30, 0.25, (100, 100, 300, 300), "Orange fur")
    print(f"\nLow confidence result:\n{result}")
    assert result.species == UNKNOWN_LABEL

    # Example: High confidence → Species accepted
    result = fusion.decide("tiger", 0.95, 0.80, (100, 100, 300, 300),
                           "Orange fur with black vertical stripes, round face")
    print(f"\nHigh confidence result:\n{result}")
    assert result.species == "tiger"

    print("\n✓ All confidence fusion tests passed!")
