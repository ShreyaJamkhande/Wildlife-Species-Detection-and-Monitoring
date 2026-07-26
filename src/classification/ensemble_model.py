"""
Ensemble Species Classifier — EfficientNet-B3 + ConvNeXt-Tiny

Combines two complementary backbones:
  • EfficientNet-B3 — excels at texture and color patterns
  • ConvNeXt-Tiny   — excels at shape and structural features

Prediction is the probability-averaged output of both models,
with optional temperature scaling for confidence calibration.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple, Optional, List, Dict
import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Temperature Scaling for Confidence Calibration
# ═══════════════════════════════════════════════════════════════════════

class TemperatureScaler(nn.Module):
    """
    Learned temperature parameter for post-hoc calibration.
    After training the classifiers, this is tuned on a held-out
    validation set to minimize NLL.
    """

    def __init__(self, temperature: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


# ═══════════════════════════════════════════════════════════════════════
# Individual Backbone Wrappers
# ═══════════════════════════════════════════════════════════════════════

class EfficientNetB3Classifier(nn.Module):
    """EfficientNet-B3 with custom classification head."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b3(weights=weights)
        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(512, num_classes),
        )

        self.feat_dim = in_features
        logger.info(f"EfficientNet-B3 classifier: {num_classes} classes, feat_dim={in_features}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature vector before the classification head."""
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        return features.flatten(1)


class ConvNeXtTinyClassifier(nn.Module):
    """ConvNeXt-Tiny with custom classification head."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.convnext_tiny(weights=weights)
        in_features = self.backbone.classifier[2].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(p=0.15),
            nn.Linear(512, num_classes),
        )

        self.feat_dim = in_features
        logger.info(f"ConvNeXt-Tiny classifier: {num_classes} classes, feat_dim={in_features}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature vector before the classification head."""
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        return features.flatten(1)


# ═══════════════════════════════════════════════════════════════════════
# Ensemble Classifier
# ═══════════════════════════════════════════════════════════════════════

class EnsembleClassifier(nn.Module):
    """
    Dual-backbone ensemble that averages softmax probabilities.

    Usage:
        model = EnsembleClassifier(num_classes=250)
        probs = model.predict(image_tensor)   # (1, 250) calibrated probs
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.35,
        temperature: float = 1.5,
        weights: Tuple[float, float] = (0.5, 0.5),
    ):
        """
        Args:
            num_classes: total species count
            pretrained: use ImageNet-pretrained backbones
            dropout: dropout rate for classification heads
            temperature: initial temperature for calibration
            weights: (w_effnet, w_convnext) must sum to 1
        """
        super().__init__()
        self.num_classes = num_classes

        self.efficientnet = EfficientNetB3Classifier(num_classes, pretrained, dropout)
        self.convnext = ConvNeXtTinyClassifier(num_classes, pretrained, dropout)
        self.temperature = TemperatureScaler(temperature)

        assert abs(sum(weights) - 1.0) < 1e-6, "Ensemble weights must sum to 1"
        self.w_eff = weights[0]
        self.w_conv = weights[1]

        logger.info(
            f"EnsembleClassifier: {num_classes} classes, "
            f"weights=({self.w_eff:.2f}, {self.w_conv:.2f})"
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns raw logits from both models.
        Use .predict() for calibrated ensemble output.
        """
        logits_eff = self.efficientnet(x)
        logits_conv = self.convnext(x)
        return logits_eff, logits_conv

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensemble prediction with temperature-calibrated probability averaging.

        Args:
            x: (B, 3, H, W) input tensor

        Returns:
            (B, num_classes) calibrated probability tensor
        """
        self.eval()
        logits_eff, logits_conv = self.forward(x)

        # Temperature-scale before softmax
        probs_eff = torch.softmax(self.temperature(logits_eff), dim=1)
        probs_conv = torch.softmax(self.temperature(logits_conv), dim=1)

        # Weighted average
        ensemble_probs = self.w_eff * probs_eff + self.w_conv * probs_conv

        return ensemble_probs

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract concatenated feature vectors from both backbones.
        Useful for downstream embedding / metric learning.
        """
        feat_eff = self.efficientnet.extract_features(x)
        feat_conv = self.convnext.extract_features(x)
        return torch.cat([feat_eff, feat_conv], dim=1)

    def get_top_k(
        self, x: torch.Tensor, k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get top-k predictions with calibrated probabilities.

        Returns:
            (top_k_indices, top_k_probs) each of shape (B, k)
        """
        probs = self.predict(x)
        return torch.topk(probs, k, dim=1)

    def load_individual_weights(
        self,
        efficientnet_path: Optional[str] = None,
        convnext_path: Optional[str] = None,
    ):
        """Load pre-trained weights for each backbone individually."""
        if efficientnet_path:
            ckpt = torch.load(efficientnet_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            self.efficientnet.load_state_dict(state, strict=False)
            logger.info(f"EfficientNet weights loaded from {efficientnet_path}")

        if convnext_path:
            ckpt = torch.load(convnext_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            self.convnext.load_state_dict(state, strict=False)
            logger.info(f"ConvNeXt weights loaded from {convnext_path}")
