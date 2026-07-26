"""
Classification module for wildlife species identification.

Provides both the original single-model classifiers and the new
advanced hierarchical ensemble pipeline.
"""

# ── Original classifiers (backward compatible) ────────────────────────
from .classifier import SpeciesClassifier, SpeciesClassificationPipeline
from .species_classifier import SpeciesClassifier as HeuristicSpeciesClassifier
from .species_classifier import create_species_classifier, SPECIES_CLASSES, SPECIES_FEATURES

# ── New advanced modules ──────────────────────────────────────────────
from .hierarchical_classifier import (
    HierarchicalClassifier,
    HierarchicalPrediction,
    HierarchicalLoss,
    WILDLIFE_TAXONOMY,
    L1_CLASSES,
    L2_CLASSES,
    L3_CLASSES,
    NUM_L1,
    NUM_L2,
    NUM_L3,
)
from .ensemble_model import (
    EnsembleClassifier,
    EfficientNetB3Classifier,
    ConvNeXtTinyClassifier,
    TemperatureScaler,
)
from .embedding_model import (
    EmbeddingNetwork,
    ArcFaceLoss,
    SpeciesFeatureBank,
)
from .confusion_resolver import (
    ConfusionResolver,
    ResolvedPrediction,
)

__all__ = [
    # Original
    'SpeciesClassifier',
    'SpeciesClassificationPipeline',
    'HeuristicSpeciesClassifier',
    'create_species_classifier',
    'SPECIES_CLASSES',
    'SPECIES_FEATURES',
    # Hierarchical
    'HierarchicalClassifier',
    'HierarchicalPrediction',
    'HierarchicalLoss',
    'WILDLIFE_TAXONOMY',
    'L1_CLASSES', 'L2_CLASSES', 'L3_CLASSES',
    'NUM_L1', 'NUM_L2', 'NUM_L3',
    # Ensemble
    'EnsembleClassifier',
    'EfficientNetB3Classifier',
    'ConvNeXtTinyClassifier',
    'TemperatureScaler',
    # Embedding
    'EmbeddingNetwork',
    'ArcFaceLoss',
    'SpeciesFeatureBank',
    # Confusion resolver
    'ConfusionResolver',
    'ResolvedPrediction',
]
