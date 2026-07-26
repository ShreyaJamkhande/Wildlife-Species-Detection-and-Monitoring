"""
Confusion Resolver — Embedding-Based Fallback for Low-Confidence Predictions

When the ensemble classifier returns confidence < threshold (default 0.65),
this module:
  1. Computes the 512-dim embedding of the ROI
  2. Queries the SpeciesFeatureBank for top-5 nearest species
  3. Selects the closest match by cosine similarity
  4. Returns corrected prediction tagged as "resolved_by_embedding"

This is the last line of defence against confusion between visually
similar species (e.g. Deer↔Antelope, Wolf↔Dog, Leopard↔Jaguar).
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

from .embedding_model import EmbeddingNetwork, SpeciesFeatureBank
from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class ResolvedPrediction:
    """Result from the confusion resolver."""
    species: str
    confidence: float
    method: str  # "classifier" or "resolved_by_embedding"
    embedding_similarity: float = 0.0
    original_species: str = ""
    original_confidence: float = 0.0


class ConfusionResolver:
    """
    Resolves low-confidence classifications using embedding similarity.

    Usage:
        resolver = ConfusionResolver(embedding_model, feature_bank)
        result = resolver.resolve(
            image_tensor,
            classifier_species="deer",
            classifier_confidence=0.42,
        )
        # result.species might be "antelope" with higher confidence
    """

    def __init__(
        self,
        embedding_model: EmbeddingNetwork,
        feature_bank: SpeciesFeatureBank,
        confidence_threshold: float = 0.65,
        min_similarity: float = 0.30,
        device: str = "cuda",
    ):
        """
        Args:
            embedding_model: trained EmbeddingNetwork
            feature_bank: built SpeciesFeatureBank with prototypes
            confidence_threshold: below this, trigger embedding resolution
            min_similarity: minimum cosine similarity to accept an embedding match
            device: compute device
        """
        self.embedding_model = embedding_model
        self.feature_bank = feature_bank
        self.confidence_threshold = confidence_threshold
        self.min_similarity = min_similarity

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)

        self.embedding_model.to(self.device)
        self.embedding_model.eval()

        logger.info(
            f"ConfusionResolver: threshold={confidence_threshold:.2f}, "
            f"min_sim={min_similarity:.2f}, "
            f"bank_size={len(feature_bank.prototypes)} species"
        )

    def should_resolve(self, confidence: float) -> bool:
        """Check if the prediction needs confusion resolution."""
        return confidence < self.confidence_threshold

    @torch.no_grad()
    def compute_embedding(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Compute L2-normalised embedding for an image.

        Args:
            image_tensor: (1, 3, H, W) or (3, H, W) tensor

        Returns:
            (embedding_dim,) numpy array
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(self.device)
        embedding = self.embedding_model(image_tensor)
        return embedding.cpu().numpy().flatten()

    def resolve(
        self,
        image_tensor: torch.Tensor,
        classifier_species: str,
        classifier_confidence: float,
        top_k: int = 5,
    ) -> ResolvedPrediction:
        """
        Attempt to resolve a low-confidence classification.

        If classifier confidence >= threshold, returns the original prediction.
        Otherwise, queries the feature bank and returns the best embedding match.

        Args:
            image_tensor: preprocessed image tensor
            classifier_species: species predicted by the ensemble classifier
            classifier_confidence: confidence of that prediction
            top_k: number of nearest species to consider

        Returns:
            ResolvedPrediction with final species and provenance
        """
        # If confidence is high enough, trust the classifier
        if not self.should_resolve(classifier_confidence):
            return ResolvedPrediction(
                species=classifier_species,
                confidence=classifier_confidence,
                method="classifier",
            )

        # Compute embedding and query feature bank
        embedding = self.compute_embedding(image_tensor)
        matches = self.feature_bank.query(embedding, top_k=top_k)

        if not matches:
            logger.warning("Feature bank returned no matches")
            return ResolvedPrediction(
                species=classifier_species,
                confidence=classifier_confidence,
                method="classifier",
                original_species=classifier_species,
                original_confidence=classifier_confidence,
            )

        best_species, best_similarity = matches[0]

        # Only override if embedding match is strong enough
        if best_similarity >= self.min_similarity:
            logger.info(
                f"Confusion resolved: {classifier_species} ({classifier_confidence:.2f}) "
                f"→ {best_species} (sim={best_similarity:.3f})"
            )
            # Blend classifier and embedding confidence
            blended_confidence = 0.4 * classifier_confidence + 0.6 * best_similarity

            return ResolvedPrediction(
                species=best_species,
                confidence=blended_confidence,
                method="resolved_by_embedding",
                embedding_similarity=best_similarity,
                original_species=classifier_species,
                original_confidence=classifier_confidence,
            )
        else:
            # Embedding match is too weak — stick with classifier
            logger.debug(
                f"Embedding match too weak (sim={best_similarity:.3f} < "
                f"{self.min_similarity:.2f}), keeping {classifier_species}"
            )
            return ResolvedPrediction(
                species=classifier_species,
                confidence=classifier_confidence,
                method="classifier",
                embedding_similarity=best_similarity,
                original_species=classifier_species,
                original_confidence=classifier_confidence,
            )

    def resolve_with_context(
        self,
        image_tensor: torch.Tensor,
        classifier_species: str,
        classifier_confidence: float,
        classifier_top5: Optional[list] = None,
    ) -> ResolvedPrediction:
        """
        Enhanced resolution that also considers the classifier's top-5 list.

        If the embedding's best match appears in the classifier's top-5,
        boost confidence (the two methods agree on the candidate set).
        """
        result = self.resolve(
            image_tensor, classifier_species, classifier_confidence
        )

        if result.method == "resolved_by_embedding" and classifier_top5:
            top5_species = [r["class_name"] if isinstance(r, dict) else r
                           for r in classifier_top5]
            if result.species in top5_species:
                # Both methods consider this species — boost confidence
                result.confidence = min(result.confidence * 1.15, 0.99)
                logger.info(
                    f"Embedding match '{result.species}' confirmed in classifier top-5, "
                    f"boosted to {result.confidence:.3f}"
                )

        return result
