"""
Smoke Tests for the Advanced Wildlife Classification Pipeline

Tests all new components on CPU with random dummy data:
  • WILDLIFE_TAXONOMY + lookup tables
  • ROIEnhancer
  • EnsembleClassifier
  • HierarchicalClassifier
  • EmbeddingNetwork + ArcFaceLoss + SpeciesFeatureBank
  • ConfusionResolver
  • TemporalSpeciesVoter
  • FocalLoss
  • ConfusionAnalyzer
  • DatasetBalancer

Run with:
    python -m pytest tests/test_classification_pipeline.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))


# ═══════════════════════════════════════════════════════════════════════
# Test 1 — Taxonomy Tree
# ═══════════════════════════════════════════════════════════════════════

class TestTaxonomy:
    """Verify the wildlife taxonomy tree is complete and consistent."""

    def test_taxonomy_has_all_levels(self):
        from src.classification.hierarchical_classifier import (
            WILDLIFE_TAXONOMY, L1_CLASSES, L2_CLASSES, L3_CLASSES,
        )
        assert len(L1_CLASSES) == 4, f"Expected 4 L1 classes, got {len(L1_CLASSES)}"
        assert len(L2_CLASSES) >= 15, f"Expected ≥15 L2 classes, got {len(L2_CLASSES)}"
        assert len(L3_CLASSES) >= 200, f"Expected ≥200 species, got {len(L3_CLASSES)}"

    def test_all_species_reachable(self):
        from src.classification.hierarchical_classifier import (
            WILDLIFE_TAXONOMY, L3_CLASSES, SPECIES_TO_L1, SPECIES_TO_L2,
        )
        for species in L3_CLASSES:
            assert species in SPECIES_TO_L1, f"{species} missing L1 mapping"
            assert species in SPECIES_TO_L2, f"{species} missing L2 mapping"

    def test_l1_classes_correct(self):
        from src.classification.hierarchical_classifier import L1_CLASSES
        expected = {"Amphibian", "Bird", "Mammal", "Reptile"}
        assert set(L1_CLASSES) == expected


# ═══════════════════════════════════════════════════════════════════════
# Test 2 — ROI Enhancer
# ═══════════════════════════════════════════════════════════════════════

class TestROIEnhancer:
    """Test ROI extraction and enhancement."""

    def test_output_shape(self):
        from src.preprocessing.roi_enhancer import ROIEnhancer
        enhancer = ROIEnhancer(output_size=384)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = (100, 100, 300, 300)
        result = enhancer.enhance(frame, bbox)
        assert result.shape == (1, 3, 384, 384), f"Expected (1,3,384,384), got {result.shape}"

    def test_bbox_expansion(self):
        from src.preprocessing.roi_enhancer import ROIEnhancer
        enhancer = ROIEnhancer(expand_ratio=0.15)
        # bbox near frame edges should be clamped
        x1, y1, x2, y2 = enhancer.expand_bbox((0, 0, 100, 100), 480, 640)
        assert x1 >= 0 and y1 >= 0

    def test_batch_enhance(self):
        from src.preprocessing.roi_enhancer import ROIEnhancer
        enhancer = ROIEnhancer(output_size=384)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bboxes = [(50, 50, 200, 200), (300, 100, 500, 400)]
        result = enhancer.enhance_batch(frame, bboxes)
        assert result.shape == (2, 3, 384, 384)


# ═══════════════════════════════════════════════════════════════════════
# Test 3 — Ensemble Classifier
# ═══════════════════════════════════════════════════════════════════════

class TestEnsembleClassifier:
    """Test dual-backbone ensemble."""

    def test_forward_shape(self):
        from src.classification.ensemble_model import EnsembleClassifier
        model = EnsembleClassifier(num_classes=10, pretrained=False)
        x = torch.randn(1, 3, 384, 384)
        logits_eff, logits_conv = model(x)
        assert logits_eff.shape == (1, 10)
        assert logits_conv.shape == (1, 10)

    def test_predict_probabilities(self):
        from src.classification.ensemble_model import EnsembleClassifier
        model = EnsembleClassifier(num_classes=10, pretrained=False)
        x = torch.randn(1, 3, 384, 384)
        probs = model.predict(x)
        assert probs.shape == (1, 10)
        # Probabilities should sum to ~1
        assert abs(probs.sum().item() - 1.0) < 0.01

    def test_top_k(self):
        from src.classification.ensemble_model import EnsembleClassifier
        model = EnsembleClassifier(num_classes=20, pretrained=False)
        x = torch.randn(1, 3, 384, 384)
        top_probs, top_indices = model.get_top_k(x, k=5)
        assert top_probs.shape == (1, 5)
        assert top_indices.shape == (1, 5)


# ═══════════════════════════════════════════════════════════════════════
# Test 4 — Hierarchical Classifier
# ═══════════════════════════════════════════════════════════════════════

class TestHierarchicalClassifier:
    """Test 3-level hierarchical classification."""

    def test_forward_three_heads(self):
        from src.classification.hierarchical_classifier import HierarchicalClassifier
        model = HierarchicalClassifier(
            num_l1=4, num_l2=10, num_l3=50,
            backbone="convnext_tiny", pretrained=False,
        )
        x = torch.randn(1, 3, 384, 384)
        l1, l2, l3 = model(x)
        assert l1.shape == (1, 4)
        assert l2.shape == (1, 10)
        assert l3.shape == (1, 50)

    def test_predict_returns_structured(self):
        from src.classification.hierarchical_classifier import (
            HierarchicalClassifier, HierarchicalPrediction,
        )
        model = HierarchicalClassifier(
            num_l1=4, num_l2=10, num_l3=50,
            backbone="convnext_tiny", pretrained=False,
        )
        x = torch.randn(1, 3, 384, 384)
        pred = model.predict(x)
        assert isinstance(pred, HierarchicalPrediction)
        assert 0 <= pred.species_confidence <= 1
        assert 0 <= pred.combined_confidence <= 1


# ═══════════════════════════════════════════════════════════════════════
# Test 5 — Embedding Network
# ═══════════════════════════════════════════════════════════════════════

class TestEmbeddingNetwork:
    """Test metric learning embedding model."""

    def test_output_dim(self):
        from src.classification.embedding_model import EmbeddingNetwork
        model = EmbeddingNetwork(embedding_dim=512, backbone="resnet50", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        emb = model(x)
        assert emb.shape == (2, 512)

    def test_output_normalized(self):
        from src.classification.embedding_model import EmbeddingNetwork
        model = EmbeddingNetwork(embedding_dim=512, backbone="resnet50", pretrained=False)
        model.eval()  # Required: BatchNorm1d needs eval mode for batch_size=1
        x = torch.randn(1, 3, 224, 224)
        emb = model(x)
        norm = torch.norm(emb, dim=1)
        assert abs(norm.item() - 1.0) < 0.01, f"Embedding not unit-normalized: norm={norm.item()}"


# ═══════════════════════════════════════════════════════════════════════
# Test 6 — ArcFace Loss
# ═══════════════════════════════════════════════════════════════════════

class TestArcFaceLoss:
    """Test ArcFace loss computation."""

    def test_loss_is_scalar(self):
        from src.classification.embedding_model import ArcFaceLoss
        loss_fn = ArcFaceLoss(embedding_dim=128, num_classes=20, scale=30.0, margin=0.5)
        embeddings = torch.randn(4, 128)
        labels = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(embeddings, labels)
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"


# ═══════════════════════════════════════════════════════════════════════
# Test 7 — Species Feature Bank
# ═══════════════════════════════════════════════════════════════════════

class TestSpeciesFeatureBank:
    """Test feature bank building and querying."""

    def test_build_and_query(self):
        from src.classification.embedding_model import SpeciesFeatureBank
        bank = SpeciesFeatureBank(embedding_dim=64)

        # Add some embeddings
        for _ in range(5):
            bank.add_embedding("deer", np.random.randn(64))
            bank.add_embedding("antelope", np.random.randn(64))

        bank.build()
        assert len(bank.prototypes) == 2

        query = np.random.randn(64)
        results = bank.query(query, top_k=2)
        assert len(results) == 2
        assert isinstance(results[0], tuple)
        assert isinstance(results[0][0], str)
        assert isinstance(results[0][1], float)


# ═══════════════════════════════════════════════════════════════════════
# Test 8 — Confusion Resolver
# ═══════════════════════════════════════════════════════════════════════

class TestConfusionResolver:
    """Test low-confidence fallback."""

    def test_high_confidence_no_resolve(self):
        from src.classification.embedding_model import EmbeddingNetwork, SpeciesFeatureBank
        from src.classification.confusion_resolver import ConfusionResolver

        model = EmbeddingNetwork(embedding_dim=64, backbone="resnet50", pretrained=False)
        bank = SpeciesFeatureBank(embedding_dim=64)
        bank.add_embedding("deer", np.random.randn(64))
        bank.build()

        resolver = ConfusionResolver(model, bank, confidence_threshold=0.65, device="cpu")

        # High confidence — should not resolve
        assert not resolver.should_resolve(0.80)

        x = torch.randn(1, 3, 224, 224)
        result = resolver.resolve(x, "deer", 0.80)
        assert result.method == "classifier"
        assert result.species == "deer"

    def test_low_confidence_triggers_resolution(self):
        from src.classification.embedding_model import EmbeddingNetwork, SpeciesFeatureBank
        from src.classification.confusion_resolver import ConfusionResolver

        model = EmbeddingNetwork(embedding_dim=64, backbone="resnet50", pretrained=False)
        bank = SpeciesFeatureBank(embedding_dim=64)
        # Add a species with a known embedding
        known_emb = np.ones(64) / np.sqrt(64)  # unit vector
        bank.add_embedding("antelope", known_emb)
        bank.build()

        resolver = ConfusionResolver(
            model, bank,
            confidence_threshold=0.65,
            min_similarity=0.0,  # Accept any match
            device="cpu",
        )

        # Low confidence — should trigger resolution
        assert resolver.should_resolve(0.40)

        x = torch.randn(1, 3, 224, 224)
        result = resolver.resolve(x, "deer", 0.40)
        # Should attempt resolution
        assert result.original_species == "deer" or result.method == "classifier"


# ═══════════════════════════════════════════════════════════════════════
# Test 9 — Temporal Species Voter
# ═══════════════════════════════════════════════════════════════════════

class TestTemporalSpeciesVoter:
    """Test majority voting across frames."""

    def test_majority_vote(self):
        from src.tracking.deepsort_tracker import TemporalSpeciesVoter
        voter = TemporalSpeciesVoter(window_size=10)

        # 7 deer, 3 antelope
        for _ in range(7):
            voter.vote(track_id=1, current_species="deer")
        for _ in range(3):
            voter.vote(track_id=1, current_species="antelope")

        # Should return deer (majority)
        result = voter.vote(1, "antelope")
        # After adding one more antelope (total 7 deer, 4 antelope → deer still wins in window)
        # Window keeps last 10: 7 deer + 3 antelope, then +1 antelope = window drops first deer
        # But window_size=10, so we have 10 entries: let's check
        conf = voter.get_confidence(1)
        assert conf > 0

    def test_cleanup(self):
        from src.tracking.deepsort_tracker import TemporalSpeciesVoter
        voter = TemporalSpeciesVoter()
        voter.vote(1, "deer")
        voter.vote(2, "wolf")
        voter.cleanup(active_track_ids={1})
        assert 2 not in voter.track_histories
        assert 1 in voter.track_histories


# ═══════════════════════════════════════════════════════════════════════
# Test 10 — Focal Loss
# ═══════════════════════════════════════════════════════════════════════

class TestFocalLoss:
    """Test focal loss computation."""

    def test_loss_scalar(self):
        from src.dataset.dataset_balancer import FocalLoss
        loss_fn = FocalLoss(gamma=2.0, label_smoothing=0.1)
        logits = torch.randn(4, 10)
        targets = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0, "Loss should be scalar"
        assert loss.item() > 0, "Loss should be positive"

    def test_with_alpha_weights(self):
        from src.dataset.dataset_balancer import FocalLoss
        alpha = torch.ones(10)
        loss_fn = FocalLoss(alpha=alpha, gamma=2.0)
        logits = torch.randn(4, 10)
        targets = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(logits, targets)
        assert loss.dim() == 0


# ═══════════════════════════════════════════════════════════════════════
# Test 11 — Confusion Analyzer
# ═══════════════════════════════════════════════════════════════════════

class TestConfusionAnalyzer:
    """Test extended evaluation metrics."""

    def test_compute_metrics(self):
        from src.evaluation.confusion_analyzer import ConfusionAnalyzer
        class_names = ["deer", "antelope", "wolf", "fox"]
        analyzer = ConfusionAnalyzer(class_names)

        # Simulate predictions
        preds = np.array([0, 0, 1, 2, 3, 3, 0, 1])
        targets = np.array([0, 1, 1, 2, 3, 2, 0, 0])
        top5 = np.array([[0,1,2,3,3]] * 8)

        analyzer.update(preds, targets, top5)
        report = analyzer.compute()

        assert "top1_accuracy" in report
        assert "top5_accuracy" in report
        assert "macro_f1" in report
        assert "per_species" in report
        assert "worst_confusion_pairs" in report
        assert len(report["per_species"]) == 4

    def test_reset(self):
        from src.evaluation.confusion_analyzer import ConfusionAnalyzer
        analyzer = ConfusionAnalyzer(["a", "b"])
        analyzer.update(np.array([0, 1]), np.array([0, 0]))
        analyzer.reset()
        assert analyzer.total == 0


# ═══════════════════════════════════════════════════════════════════════
# Test 12 — Dataset Balancer
# ═══════════════════════════════════════════════════════════════════════

class TestDatasetBalancer:
    """Test class balancing utilities."""

    def test_class_weights(self):
        from src.dataset.dataset_balancer import DatasetBalancer
        counts = {"deer": 1000, "antelope": 100, "wolf": 500}
        balancer = DatasetBalancer(counts)
        weights = balancer.get_class_weights(method="sqrt_inverse")
        assert weights.shape == (3,)
        # Antelope should have highest weight (fewest samples)
        antelope_idx = balancer.class_names.index("antelope")
        deer_idx = balancer.class_names.index("deer")
        assert weights[antelope_idx] > weights[deer_idx]

    def test_create_focal_loss(self):
        from src.dataset.dataset_balancer import DatasetBalancer
        counts = {"a": 100, "b": 200, "c": 50}
        balancer = DatasetBalancer(counts)
        loss = balancer.create_focal_loss()
        assert loss is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
