"""
Integrated wildlife detection pipeline.
Combines preprocessing, detection, and tracking.
Classification is DISABLED — only YOLO detection is used.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path

from .preprocessing import ImageProcessor, VideoProcessor
from .detection import YOLODetector, Detection
from .tracking import DeepSORT
from .database import DatabaseManager
from .utils import get_logger

logger = get_logger(__name__)


class WildlifeDetectionPipeline:
    """
    Complete wildlife detection pipeline.
    Flow: Image → YOLO Detection → DeepSORT Tracking → Display
    Classification is completely disabled.
    """

    def __init__(
        self,
        use_detection: bool = True,
        use_classification: bool = False,
        use_tracking: bool = True,
        use_database: bool = True,
        device: str = 'cuda'
    ):
        logger.info("Initializing Wildlife Detection Pipeline")

        self.image_processor = ImageProcessor()

        # ✅ DETECTOR — Custom YOLOv8 Model
        if use_detection:
            self.detector = YOLODetector(device=device)
            logger.info("Custom-trained YOLO detector enabled")
        else:
            self.detector = None

        # ✅ CLASSIFICATION ALWAYS DISABLED
        self.classifier = None
        self.use_classification = False
        logger.info("Classification DISABLED (YOLO-only mode)")

        # ✅ TRACKER
        if use_tracking:
            # Disable built-in temporal voting to avoid long-window label bias.
            # We'll apply a lightweight 1-2 frame stabilization here in the pipeline.
            self.tracker = DeepSORT(enable_temporal_voting=False)
            logger.info("Tracking enabled")
        else:
            self.tracker = None

        # ✅ DATABASE
        if use_database:
            self.db = DatabaseManager()
            logger.info("Database enabled")
        else:
            self.db = None

        self.use_detection = use_detection
        self.use_tracking = use_tracking
        self.use_database = use_database

        # Lightweight temporal stability for label flicker.
        # Rule: when a label changes, keep previous label for 1-2 frames ONLY if
        # confidence is similar; do not keep old label if new confidence is higher.
        self._track_label_memory: Dict[int, Dict[str, object]] = {}
        self._label_hold_frames: int = 2
        self._conf_similarity_delta: float = 0.08

        logger.info("Pipeline initialized successfully")

    @classmethod
    def from_config(cls, **kwargs):
        """Create pipeline from config. Accepts same kwargs as __init__."""
        return cls(**kwargs)

    def process_image(
        self,
        image: np.ndarray,
        save_to_db: bool = True
    ) -> Dict:
        """
        Process single image through complete pipeline.
        Flow: Preprocess → YOLO Detect → DeepSORT Track → Draw

        Args:
            image: Input image (BGR format)
            save_to_db: Save detections to database

        Returns:
            Dictionary with results
        """
        results = {
            'detections': [],
            'image_processed': image.copy()
        }

        # 1. Image passes straight to detector (YOLO natively handles internal letterboxing and aspect ratio)
        
        # 2. Object Detection (YOLO only)
        if self.detector:
            detections = self.detector.detect(image)
            results['detections'] = detections

            logger.debug(f"YOLO returned {len(detections)} detections")

            # 3. Tracking (if enabled)
            if self.tracker and detections:
                tracked_detections = self.tracker.update(detections)
                # Apply lightweight temporal stability in the pipeline thread.
                results['detections'] = self._stabilize_labels(tracked_detections)
                logger.debug(f"Tracker returned {len(tracked_detections)} tracked detections")

            # 4. Database logging (if enabled)
            if self.db and save_to_db:
                for det in results['detections']:
                    try:
                        self.db.add_detection(
                            species_name=det.class_name,
                            confidence=det.confidence,
                            bbox=det.bbox
                        )
                    except Exception as e:
                        logger.error(f"Error saving to database: {e}")

            # 5. Draw results directly on the original resolution frame
            results['image_processed'] = self.detector.draw_detections(
                image,
                results['detections'],
                show_track_id=self.use_tracking
            )

        return results

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        skip_frames: int = 1,
        max_frames: Optional[int] = None
    ) -> Dict:
        """
        Process video file through pipeline.

        Args:
            video_path: Path to input video
            output_path: Path to save output video (None = don't save)
            skip_frames: Process every Nth frame
            max_frames: Maximum frames to process

        Returns:
            Dictionary with statistics
        """
        logger.info(f"Processing video: {video_path}")

        video_processor = VideoProcessor(video_path, skip_frames=skip_frames)

        if not video_processor.open():
            logger.error("Failed to open video")
            return {}

        # Initialize video writer if output path provided
        writer = None
        if output_path:
            from .preprocessing import VideoWriter
            writer = VideoWriter(output_path, fps=video_processor.original_fps)

        total_detections = 0
        total_frames = 0
        species_counts = {}

        for frame_idx, frame in video_processor.frame_generator():
            # Process frame
            results = self.process_image(frame, save_to_db=False)

            # Update statistics
            total_frames += 1
            total_detections += len(results['detections'])

            for det in results['detections']:
                species_counts[det.class_name] = species_counts.get(det.class_name, 0) + 1

            # Write to output video
            if writer:
                writer.write_frame(results['image_processed'])

            # Check max frames
            if max_frames and total_frames >= max_frames:
                break

            # Log progress
            if total_frames % 100 == 0:
                logger.info(f"Processed {total_frames} frames")

        # Cleanup
        video_processor.release()
        if writer:
            writer.release()

        # Return statistics
        stats = {
            'total_frames': total_frames,
            'total_detections': total_detections,
            'species_counts': species_counts,
            'avg_detections_per_frame': total_detections / total_frames if total_frames > 0 else 0
        }

        logger.info(f"Video processing complete: {stats}")
        return stats

    def reset(self):
        """Reset pipeline state."""
        self._track_label_memory.clear()
        if self.tracker:
            self.tracker.reset()
        logger.info("Pipeline reset")

    def _stabilize_labels(self, detections: List[Detection]) -> List[Detection]:
        """
        Light-only temporal label stabilization for UI stability.

        If a track's label changes:
          - keep previous label for 1-2 frames ONLY if confidence is similar
          - if new confidence is higher, switch immediately (no forced old label)
        """
        if not detections:
            return detections

        active_ids = {int(det.track_id) for det in detections if det.track_id is not None}
        for tid in list(self._track_label_memory.keys()):
            if tid not in active_ids:
                del self._track_label_memory[tid]

        for det in detections:
            if det.track_id is None:
                continue

            tid = int(det.track_id)
            cur_label = str(det.class_name)
            cur_conf = float(det.confidence)

            mem = self._track_label_memory.get(tid)
            if mem is None:
                self._track_label_memory[tid] = {
                    "label": cur_label,
                    "conf": cur_conf,
                    "hold": 0,
                }
                continue

            prev_label = str(mem["label"])
            prev_conf = float(mem["conf"])
            hold = int(mem.get("hold", 0))

            if cur_label == prev_label:
                # Same label: update stored confidence (helps decide future transitions)
                if cur_conf >= prev_conf:
                    mem["conf"] = cur_conf
                mem["hold"] = 0
                continue

            # Label changed
            if hold > 0:
                # Keep previous label only while confidence stays "similar".
                # If the new confidence diverges, accept the new label immediately.
                if abs(cur_conf - prev_conf) <= self._conf_similarity_delta:
                    # If the new confidence is higher, do not force the old label.
                    if cur_conf > prev_conf:
                        mem["label"] = cur_label
                        mem["conf"] = cur_conf
                        mem["hold"] = 0
                    else:
                        det.class_name = prev_label
                        det.confidence = prev_conf
                        mem["hold"] = hold - 1
                else:
                    mem["label"] = cur_label
                    mem["conf"] = cur_conf
                    mem["hold"] = 0
                continue

            # Not holding yet: decide whether to hold based on confidence similarity
            if abs(cur_conf - prev_conf) <= self._conf_similarity_delta and cur_conf <= prev_conf:
                # Similar confidence + not higher -> hold previous for 1-2 frames
                det.class_name = prev_label
                det.confidence = prev_conf
                mem["hold"] = self._label_hold_frames
            else:
                # Confidence not similar OR new is higher -> accept new label immediately
                mem["label"] = cur_label
                mem["conf"] = cur_conf

        return detections


if __name__ == "__main__":
    # Test pipeline
    logger.info("Testing Wildlife Detection Pipeline")

    # Initialize pipeline
    pipeline = WildlifeDetectionPipeline(
        use_detection=True,
        use_classification=False,
        use_tracking=True,
        use_database=False,
        device='cpu'
    )

    # Create test image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Process image
    results = pipeline.process_image(test_image)

    print(f"\nProcessing Results:")
    print(f"  Detections: {len(results['detections'])}")

    logger.info("Pipeline test completed")
