"""Preprocessing package for wildlife monitoring system."""

from .image_processor import ImageProcessor, DataAugmentation, resize_with_aspect_ratio
from .video_processor import VideoProcessor, VideoWriter, extract_frames, create_video_from_images

__all__ = [
    'ImageProcessor',
    'DataAugmentation',
    'resize_with_aspect_ratio',
    'VideoProcessor',
    'VideoWriter',
    'extract_frames',
    'create_video_from_images',
]
