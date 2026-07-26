"""Evaluation package for wildlife monitoring system."""

from .metrics import DetectionEvaluator, ClassificationEvaluator, save_evaluation_results, generate_evaluation_report

__all__ = ['DetectionEvaluator', 'ClassificationEvaluator', 'save_evaluation_results', 'generate_evaluation_report']
