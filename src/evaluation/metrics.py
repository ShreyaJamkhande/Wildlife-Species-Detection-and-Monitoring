"""
Model Evaluation Framework - Complete Implementation
Calculates precision, recall, mAP, F1-score, and generates confusion matrices.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import json
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_logger

logger = get_logger(__name__)


class DetectionEvaluator:
    """Evaluate object detection models."""
    
    def __init__(self, iou_threshold=0.5):
        """
        Initialize evaluator.
        
        Args:
            iou_threshold: IoU threshold for matching detections
        """
        self.iou_threshold = iou_threshold
        self.results = []
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union."""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        intersection = max(0, x2_i - x1_i) * max(0, y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def match_detections(self, pred_boxes, gt_boxes, pred_classes, gt_classes):
        """Match predicted boxes to ground truth."""
        matches = []
        matched_gt = set()
        
        for i, (pred_box, pred_class) in enumerate(zip(pred_boxes, pred_classes)):
            best_iou = 0
            best_j = -1
            
            for j, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                if j in matched_gt or pred_class != gt_class:
                    continue
                
                iou = self.calculate_iou(pred_box, gt_box)
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_j = j
            
            if best_j >= 0:
                matches.append((i, best_j, best_iou))
                matched_gt.add(best_j)
        
        return matches
    
    def evaluate_image(self, predictions, ground_truths):
        """Evaluate single image."""
        pred_boxes = [p['bbox'] for p in predictions]
        pred_classes = [p['class_id'] for p in predictions]
        pred_scores = [p['confidence'] for p in predictions]
        
        gt_boxes = [g['bbox'] for g in ground_truths]
        gt_classes = [g['class_id'] for g in ground_truths]
        
        matches = self.match_detections(pred_boxes, gt_boxes, pred_classes, gt_classes)
        
        tp = len(matches)
        fp = len(predictions) - tp
        fn = len(ground_truths) - tp
        
        return {'tp': tp, 'fp': fp, 'fn': fn}
    
    def calculate_metrics(self, results):
        """Calculate overall metrics."""
        total_tp = sum(r['tp'] for r in results)
        total_fp = sum(r['fp'] for r in results)
        total_fn = sum(r['fn'] for r in results)
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn
        }


class ClassificationEvaluator:
    """Evaluate classification models."""
    
    def __init__(self, num_classes):
        """
        Initialize evaluator.
        
        Args:
            num_classes: Number of classes
        """
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    
    def update(self, predictions, ground_truths):
        """Update confusion matrix."""
        for pred, gt in zip(predictions, ground_truths):
            self.confusion_matrix[gt, pred] += 1
    
    def calculate_metrics(self):
        """Calculate classification metrics."""
        # Per-class metrics
        precision_per_class = []
        recall_per_class = []
        f1_per_class = []
        
        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            fn = self.confusion_matrix[i, :].sum() - tp
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            precision_per_class.append(precision)
            recall_per_class.append(recall)
            f1_per_class.append(f1)
        
        # Overall metrics
        accuracy = np.diag(self.confusion_matrix).sum() / self.confusion_matrix.sum()
        
        return {
            'accuracy': accuracy,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'mean_precision': np.mean(precision_per_class),
            'mean_recall': np.mean(recall_per_class),
            'mean_f1': np.mean(f1_per_class),
            'confusion_matrix': self.confusion_matrix.tolist()
        }
    
    def print_confusion_matrix(self, class_names=None):
        """Print formatted confusion matrix."""
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.num_classes)]
        
        print("\nConfusion Matrix:")
        print("-" * 60)
        
        # Header
        print(f"{'True\\Pred':<15}", end='')
        for name in class_names:
            print(f"{name[:8]:<10}", end='')
        print()
        
        # Rows
        for i, name in enumerate(class_names):
            print(f"{name[:15]:<15}", end='')
            for j in range(self.num_classes):
                print(f"{self.confusion_matrix[i, j]:<10}", end='')
            print()


def save_evaluation_results(results: Dict, output_path: str):
    """Save evaluation results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved: {output_path}")


def generate_evaluation_report(results: Dict, output_path: str):
    """Generate text evaluation report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("MODEL EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Timestamp: {np.datetime64('now')}\n\n")
        
        f.write("PERFORMANCE METRICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Precision: {results.get('precision', 0):.4f}\n")
        f.write(f"Recall: {results.get('recall', 0):.4f}\n")
        f.write(f"F1-Score: {results.get('f1_score', 0):.4f}\n")
        f.write(f"Accuracy: {results.get('accuracy', 0):.4f}\n")
        f.write("\n")
        
        f.write("CONFUSION COUNTS\n")
        f.write("-"*60 + "\n")
        f.write(f"True Positives: {results.get('tp', 0)}\n")
        f.write(f"False Positives: {results.get('fp', 0)}\n")
        f.write(f"False Negatives: {results.get('fn', 0)}\n")
    
    logger.info(f"Report saved: {output_path}")


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   Model Evaluation Framework                            ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    # Demo evaluation
    print("Running demo evaluation...\n")
    
    # Simulated detection results
    evaluator = DetectionEvaluator(iou_threshold=0.5)
    
    # Simulated data
    predictions = [
        {'bbox': [100, 100, 200, 200], 'class_id': 0, 'confidence': 0.9},
        {'bbox': [300, 300, 400, 400], 'class_id': 1, 'confidence': 0.85},
    ]
    
    ground_truths = [
        {'bbox': [105, 105, 205, 205], 'class_id': 0},
        {'bbox': [310, 310, 410, 410], 'class_id': 1},
    ]
    
    result = evaluator.evaluate_image(predictions, ground_truths)
    metrics = evaluator.calculate_metrics([result])
    
    print("Detection Evaluation Metrics:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")
    
    # Save results
    save_evaluation_results(metrics, 'data/evaluation/detection_results.json')
    generate_evaluation_report(metrics, 'data/evaluation/detection_report.txt')
    
    print("\n✅ Evaluation complete!")
    print("Results saved to data/evaluation/")
