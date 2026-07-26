"""
Confusion Analyzer — Extended Evaluation with Per-Species Metrics

Computes:
  • Top-1 and Top-5 accuracy
  • Per-species precision, recall, F1
  • Full confusion matrix
  • Worst confusion pairs (e.g., Deer↔Antelope)
  • Automatic JSON/text report export
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime

from ..utils import get_logger

logger = get_logger(__name__)


class ConfusionAnalyzer:
    """
    Track predictions over an entire evaluation run and compute
    comprehensive per-species metrics.

    Usage:
        analyzer = ConfusionAnalyzer(class_names)
        for batch in dataloader:
            preds, targets = model(batch)
            analyzer.update(preds, targets, top5_preds)
        report = analyzer.compute()
        analyzer.export("data/evaluation/confusion_report.json")
    """

    def __init__(self, class_names: List[str]):
        """
        Args:
            class_names: ordered list of species names (index = class ID)
        """
        self.class_names = class_names
        self.num_classes = len(class_names)

        # Confusion matrix: rows=true, cols=predicted
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

        self.top5_correct = 0
        self.top1_correct = 0
        self.total = 0

    def update(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        top5_predictions: Optional[np.ndarray] = None,
    ):
        """
        Update with a batch of predictions.

        Args:
            predictions: (B,) predicted class indices
            targets: (B,) ground-truth class indices
            top5_predictions: (B, 5) top-5 predicted indices (optional)
        """
        batch_size = len(predictions)
        self.total += batch_size

        for pred, target in zip(predictions, targets):
            pred, target = int(pred), int(target)
            if 0 <= target < self.num_classes and 0 <= pred < self.num_classes:
                self.confusion_matrix[target, pred] += 1
            if pred == target:
                self.top1_correct += 1

        if top5_predictions is not None:
            for top5, target in zip(top5_predictions, targets):
                target = int(target)
                if target in top5:
                    self.top5_correct += 1

    def compute(self) -> Dict:
        """
        Compute all metrics.

        Returns:
            Dictionary with top-1/5 accuracy, per-species metrics, confusion pairs, etc.
        """
        # ── Global accuracy ───────────────────────────────────────────
        top1_acc = self.top1_correct / max(self.total, 1)
        top5_acc = self.top5_correct / max(self.total, 1)

        # ── Per-species metrics ───────────────────────────────────────
        per_species = {}
        precisions, recalls, f1s = [], [], []

        for i, name in enumerate(self.class_names):
            tp = int(self.confusion_matrix[i, i])
            fp = int(self.confusion_matrix[:, i].sum() - tp)
            fn = int(self.confusion_matrix[i, :].sum() - tp)

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = (
                2 * precision * recall / max(precision + recall, 1e-8)
            )

            per_species[name] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": tp + fn,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }

            if tp + fn > 0:  # only count species that appear in test set
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)

        # ── Worst confusion pairs ────────────────────────────────────
        confusion_pairs = self._find_confusion_pairs(top_n=20)

        # ── Build report ──────────────────────────────────────────────
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_samples": self.total,
            "num_classes": self.num_classes,
            "top1_accuracy": round(top1_acc, 4),
            "top5_accuracy": round(top5_acc, 4),
            "macro_precision": round(float(np.mean(precisions)), 4) if precisions else 0.0,
            "macro_recall": round(float(np.mean(recalls)), 4) if recalls else 0.0,
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            "per_species": per_species,
            "worst_confusion_pairs": confusion_pairs,
        }

        return report

    def _find_confusion_pairs(self, top_n: int = 20) -> List[Dict]:
        """
        Find the most confused species pairs.

        Returns:
            List of {true, predicted, count} dicts sorted by count
        """
        pairs = []
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                if i != j and self.confusion_matrix[i, j] > 0:
                    pairs.append({
                        "true": self.class_names[i],
                        "predicted": self.class_names[j],
                        "count": int(self.confusion_matrix[i, j]),
                    })

        pairs.sort(key=lambda x: x["count"], reverse=True)
        return pairs[:top_n]

    def export(self, path: str):
        """Export full confusion report to JSON."""
        report = self.compute()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Store confusion matrix separately (too large for inline)
        report["confusion_matrix_shape"] = list(self.confusion_matrix.shape)

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        # Also save the raw confusion matrix as a .npy file
        matrix_path = output_path.with_suffix(".npy")
        np.save(str(matrix_path), self.confusion_matrix)

        logger.info(f"Confusion report exported to {output_path}")

    def print_summary(self, top_n_worst: int = 10):
        """Print a human-readable summary."""
        report = self.compute()

        print("\n" + "=" * 60)
        print("  CLASSIFICATION EVALUATION REPORT")
        print("=" * 60)
        print(f"  Total samples:    {report['total_samples']:,}")
        print(f"  Top-1 Accuracy:   {report['top1_accuracy']:.2%}")
        print(f"  Top-5 Accuracy:   {report['top5_accuracy']:.2%}")
        print(f"  Macro Precision:  {report['macro_precision']:.4f}")
        print(f"  Macro Recall:     {report['macro_recall']:.4f}")
        print(f"  Macro F1:         {report['macro_f1']:.4f}")

        pairs = report["worst_confusion_pairs"]
        if pairs:
            print(f"\n  Top-{min(top_n_worst, len(pairs))} Worst Confusion Pairs:")
            print(f"  {'True':<20} {'Predicted':<20} {'Count':>6}")
            print("  " + "-" * 48)
            for p in pairs[:top_n_worst]:
                print(f"  {p['true']:<20} {p['predicted']:<20} {p['count']:>6}")

        print("=" * 60 + "\n")

    def reset(self):
        """Reset all accumulated metrics."""
        self.confusion_matrix[:] = 0
        self.top5_correct = 0
        self.top1_correct = 0
        self.total = 0
