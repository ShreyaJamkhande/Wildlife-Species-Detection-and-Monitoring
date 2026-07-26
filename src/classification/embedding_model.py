"""
Metric Learning Embedding Model — ArcFace Loss + Species Feature Bank

Trains a 512-dim embedding space where visually similar but distinct species
(e.g., Deer vs Antelope, Wolf vs Dog, Leopard vs Jaguar) are pushed apart
by angular margin.

The SpeciesFeatureBank stores per-species prototype embeddings and supports
fast cosine similarity queries for confusion resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path

from ..utils import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# ArcFace Loss
# ═══════════════════════════════════════════════════════════════════════

class ArcFaceLoss(nn.Module):
    """
    Additive Angular Margin Loss (ArcFace / InsightFace).

    Pushes embeddings of different classes apart by adding an angular
    margin to the cosine similarity between features and class centroids.
    Especially useful for fine-grained recognition where classes are
    visually similar.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 250,
        scale: float = 30.0,
        margin: float = 0.50,
    ):
        """
        Args:
            embedding_dim: dimensionality of the embedding vector
            num_classes: number of species classes
            scale: scaling factor (temperature)
            margin: additive angular margin in radians
        """
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.num_classes = num_classes

        # Weight matrix — each column is a class centroid
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = np.cos(margin)
        self.sin_m = np.sin(margin)
        # Threshold to prevent cos(theta + m) from going < cos(pi)
        self.th = np.cos(np.pi - margin)
        self.mm = np.sin(np.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (B, embedding_dim) L2-normalised embeddings
            labels: (B,) ground-truth class indices

        Returns:
            ArcFace cross-entropy loss
        """
        # Normalize
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cosine = F.linear(embeddings, weight)  # (B, num_classes)
        sine = torch.sqrt(1.0 - torch.clamp(cosine * cosine, 0, 1))

        # cos(theta + m) = cos(theta)cos(m) - sin(theta)sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # Numerical stability: when cos(theta) < threshold, use linear approx
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot encode targets
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # Apply margin only to the correct class
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.scale

        return F.cross_entropy(output, labels)


# ═══════════════════════════════════════════════════════════════════════
# Embedding Network
# ═══════════════════════════════════════════════════════════════════════

class EmbeddingNetwork(nn.Module):
    """
    Produces 512-dim L2-normalised embeddings from wildlife images.

    Architecture:
        ResNet50 backbone (frozen or fine-tuned) → projection MLP → L2 norm
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        backbone: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Load backbone
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            base = models.resnet50(weights=weights)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
        elif backbone == "efficientnet_b3":
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b3(weights=weights)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported embedding backbone: {backbone}")

        self.backbone = base
        self.feat_dim = feat_dim

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            logger.info("Embedding backbone frozen")

        # Projection MLP
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_dim),
        )

        logger.info(
            f"EmbeddingNetwork: backbone={backbone}, feat_dim={feat_dim}, "
            f"emb_dim={embedding_dim}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract L2-normalised embedding.

        Args:
            x: (B, 3, H, W) input tensor

        Returns:
            (B, embedding_dim) normalised embedding
        """
        feat = self.backbone(x)
        if feat.dim() == 4:
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        emb = self.projector(feat)
        return F.normalize(emb, p=2, dim=1)


# ═══════════════════════════════════════════════════════════════════════
# Species Feature Bank
# ═══════════════════════════════════════════════════════════════════════

class SpeciesFeatureBank:
    """
    Stores per-species prototype embeddings (centroids).

    After training the EmbeddingNetwork, we compute the mean embedding
    for each species from the training set.  At inference time, a query
    embedding is compared against all prototypes via cosine similarity.
    """

    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim
        self.prototypes: Dict[str, np.ndarray] = {}  # species → mean embedding
        self.all_embeddings: Dict[str, List[np.ndarray]] = {}  # for building

    def add_embedding(self, species: str, embedding: np.ndarray):
        """Accumulate embeddings for a species (call during bank building)."""
        if species not in self.all_embeddings:
            self.all_embeddings[species] = []
        self.all_embeddings[species].append(embedding)

    def build(self):
        """Compute prototype centroids from accumulated embeddings."""
        self.prototypes = {}
        for species, embs in self.all_embeddings.items():
            stacked = np.stack(embs, axis=0)
            centroid = stacked.mean(axis=0)
            # L2-normalise the centroid
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            self.prototypes[species] = centroid

        logger.info(f"Feature bank built: {len(self.prototypes)} species prototypes")

    @torch.no_grad()
    def build_from_dataloader(
        self,
        model: EmbeddingNetwork,
        dataloader,
        class_names: List[str],
        device: str = "cuda",
    ):
        """
        Build the feature bank directly from a DataLoader.

        Args:
            model: trained EmbeddingNetwork
            dataloader: yields (images, labels) batches
            class_names: index-to-species mapping
            device: compute device
        """
        model.eval()
        model.to(device)
        self.all_embeddings = {}

        for images, labels in dataloader:
            images = images.to(device)
            embeddings = model(images).cpu().numpy()

            for emb, label_idx in zip(embeddings, labels.numpy()):
                species = class_names[label_idx] if label_idx < len(class_names) else f"class_{label_idx}"
                self.add_embedding(species, emb)

        self.build()

    def query(
        self, embedding: np.ndarray, top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find top-k nearest species by cosine similarity.

        Args:
            embedding: (embedding_dim,) query vector (should be L2 normalised)
            top_k: number of results

        Returns:
            List of (species_name, similarity_score) sorted descending
        """
        if not self.prototypes:
            logger.warning("Feature bank is empty — call build() first")
            return []

        # Normalise query
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        similarities = []
        for species, proto in self.prototypes.items():
            sim = float(np.dot(embedding, proto))
            similarities.append((species, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def save(self, path: str):
        """Save feature bank to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(save_path),
            **{species: proto for species, proto in self.prototypes.items()},
        )
        logger.info(f"Feature bank saved to {path} ({len(self.prototypes)} species)")

    def load(self, path: str):
        """Load feature bank from disk."""
        data = np.load(path, allow_pickle=False)
        self.prototypes = {key: data[key] for key in data.files}
        logger.info(f"Feature bank loaded from {path} ({len(self.prototypes)} species)")
