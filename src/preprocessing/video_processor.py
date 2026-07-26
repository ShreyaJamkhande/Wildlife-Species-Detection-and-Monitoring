"""
Video processing module for wildlife monitoring system.
Handles frame extraction, temporal processing, and video I/O.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Optional, Tuple, List
import imageio

from ..utils import get_logger

logger = get_logger(__name__)


class VideoProcessor:
    """
    Video processing for wildlife detection and tracking.
    Supports various input sources: video files, webcam, IP cameras.
    """
    
    def __init__(
        self,
        source: str = "0",
        target_fps: Optional[int] = None,
        skip_frames: int = 1,
        max_frame_width: int = 1920,
        max_frame_height: int = 1080
    ):
        """
        Initialize video processor.
        
        Args:
            source: Video source (file path, webcam index, or RTSP URL)
            target_fps: Target FPS for processing (None = process all frames)
            skip_frames: Process every Nth frame (1 = all frames)
            max_frame_width: Maximum frame width
            max_frame_height: Maximum frame height
        """
        self.source = source
        self.target_fps = target_fps
        self.skip_frames = skip_frames
        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        
        self.cap = None
        self.original_fps = None
        self.frame_count = 0
        self.current_frame_idx = 0
        
        logger.info(f"VideoProcessor initialized with source: {source}")
    
    def open(self) -> bool:
        """
        Open video source.
        
        Returns:
            True if successful, False otherwise
        """
        # Check if source is webcam index
        if self.source.isdigit():
            self.cap = cv2.VideoCapture(int(self.source))
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open video source: {self.source}")
            return False
        
        # Get video properties
        self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Video opened: {width}x{height} @ {self.original_fps:.2f} FPS")
        logger.info(f"Total frames: {self.frame_count}")
        
        return True
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame from video source.
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            logger.error("Video source not opened")
            return False, None
        
        success, frame = self.cap.read()
        
        if success:
            self.current_frame_idx += 1
            
            # Resize if frame is too large
            h, w = frame.shape[:2]
            if w > self.max_frame_width or h > self.max_frame_height:
                scale = min(self.max_frame_width / w, self.max_frame_height / h)
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h))
        
        return success, frame
    
    def frame_generator(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Generator that yields frames from video source.
        
        Yields:
            Tuple of (frame_index, frame)
        """
        if not self.open():
            return
        
        frame_idx = 0
        
        while True:
            # Skip frames if specified
            if self.skip_frames > 1 and frame_idx % self.skip_frames != 0:
                success, _ = self.read_frame()
                if not success:
                    break
                frame_idx += 1
                continue
            
            success, frame = self.read_frame()
            
            if not success:
                break
            
            yield frame_idx, frame
            frame_idx += 1
        
        self.release()
    
    def get_frame_at(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get specific frame by index.
        
        Args:
            frame_idx: Frame index
            
        Returns:
            Frame if successful, None otherwise
        """
        if self.cap is None:
            if not self.open():
                return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = self.cap.read()
        
        return frame if success else None
    
    def get_progress(self) -> float:
        """
        Get current processing progress.
        
        Returns:
            Progress as percentage (0-100)
        """
        if self.frame_count == 0:
            return 0.0
        
        return (self.current_frame_idx / self.frame_count) * 100
    
    def release(self):
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Video source released")
    
    def __del__(self):
        """Destructor to ensure resources are released."""
        self.release()


class VideoWriter:
    """
    Video writer for saving processed videos with detections.
    """
    
    def __init__(
        self,
        output_path: str,
        fps: float = 30.0,
        frame_size: Optional[Tuple[int, int]] = None,
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer.
        
        Args:
            output_path: Output video file path
            fps: Frames per second
            frame_size: (width, height) of output video
            codec: Video codec (mp4v, XVID, H264, etc.)
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec
        
        self.writer = None
        self.frame_count = 0
        
        # Create output directory if needed
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"VideoWriter initialized: {output_path}")
    
    def open(self, frame_size: Tuple[int, int]):
        """
        Open video writer.
        
        Args:
            frame_size: (width, height) of video
        """
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            self.fps,
            frame_size
        )
        
        if not self.writer.isOpened():
            logger.error(f"Failed to open video writer: {self.output_path}")
            return False
        
        logger.info(f"Video writer opened: {frame_size} @ {self.fps} FPS")
        return True
    
    def write_frame(self, frame: np.ndarray):
        """
        Write frame to video.
        
        Args:
            frame: Frame to write (BGR format)
        """
        if self.writer is None:
            # Auto-initialize with first frame
            h, w = frame.shape[:2]
            self.open((w, h))
        
        self.writer.write(frame)
        self.frame_count += 1
    
    def release(self):
        """Release video writer resources."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            logger.info(f"Video saved: {self.output_path} ({self.frame_count} frames)")
    
    def __del__(self):
        """Destructor to ensure resources are released."""
        self.release()


def extract_frames(
    video_path: str,
    output_dir: str,
    skip_frames: int = 30,
    max_frames: Optional[int] = None
) -> List[str]:
    """
    Extract frames from video and save as images.
    Useful for creating datasets from video footage.
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save extracted frames
        skip_frames: Extract every Nth frame
        max_frames: Maximum number of frames to extract
        
    Returns:
        List of saved frame paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    processor = VideoProcessor(video_path, skip_frames=skip_frames)
    saved_frames = []
    
    for frame_idx, frame in processor.frame_generator():
        # Save frame
        frame_path = output_path / f"frame_{frame_idx:06d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        saved_frames.append(str(frame_path))
        
        logger.info(f"Extracted frame {frame_idx}")
        
        # Check max frames limit
        if max_frames and len(saved_frames) >= max_frames:
            break
    
    logger.info(f"Extracted {len(saved_frames)} frames to {output_dir}")
    return saved_frames


def create_video_from_images(
    image_paths: List[str],
    output_path: str,
    fps: float = 30.0
):
    """
    Create video from sequence of images.
    
    Args:
        image_paths: List of image file paths
        output_path: Output video path
        fps: Frames per second
    """
    if not image_paths:
        logger.error("No images provided")
        return
    
    # Read first image to get dimensions
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        logger.error(f"Failed to read first image: {image_paths[0]}")
        return
    
    h, w = first_frame.shape[:2]
    
    # Initialize writer
    writer = VideoWriter(output_path, fps=fps, frame_size=(w, h))
    writer.open((w, h))
    
    # Write all frames
    for img_path in image_paths:
        frame = cv2.imread(img_path)
        if frame is not None:
            writer.write_frame(frame)
    
    writer.release()
    logger.info(f"Created video from {len(image_paths)} images")


if __name__ == "__main__":
    # Test video processing
    print("Video Processing Module Test")
    print("-" * 40)
    
    # Test webcam (index 0)
    # processor = VideoProcessor(source="0")
    # if processor.open():
    #     success, frame = processor.read_frame()
    #     if success:
    #         print(f"Successfully read frame: {frame.shape}")
    #     processor.release()
    
    logger.info("Video processing module loaded successfully")
