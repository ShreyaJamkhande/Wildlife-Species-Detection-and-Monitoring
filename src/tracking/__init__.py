"""Tracking package for wildlife monitoring system."""

from .deepsort_tracker import DeepSORT, KalmanBoxTracker

__all__ = ['DeepSORT', 'KalmanBoxTracker']
