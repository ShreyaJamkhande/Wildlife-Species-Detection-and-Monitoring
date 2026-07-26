"""Training package for wildlife monitoring system."""

from .train_model import DetectionTrainer, ClassificationTrainer, create_dataset_yaml

__all__ = ['DetectionTrainer', 'ClassificationTrainer', 'create_dataset_yaml']
