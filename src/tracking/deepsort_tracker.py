"""
DeepSORT tracker for multi-object tracking.
Based on "Simple Online and Realtime Tracking with a Deep Association Metric" (Wojke et al., 2017)
"""

import numpy as np
from typing import List, Tuple, Optional
from collections import deque
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

from ..detection import Detection
from ..utils import get_logger

logger = get_logger(__name__)


class KalmanBoxTracker:
    """
    Kalman Filter for tracking bounding boxes.
    State: [x, y, s, r, vx, vy, vs] where (x,y) is center, s is scale, r is aspect ratio.
    """
    
    count = 0  # Track ID counter
    
    def __init__(self, bbox: Tuple[float, float, float, float]):
        """
        Initialize Kalman filter for bounding box tracking.
        
        Args:
            bbox: Initial bounding box (x1, y1, x2, y2)
        """
        # Initialize Kalman filter
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Measurement noise
        self.kf.R[2:, 2:] *= 10.0
        
        # Process noise
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        # Initialize state
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)
        
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
    
    def update(self, bbox: Tuple[float, float, float, float]):
        """
        Update tracker with new detection.
        
        Args:
            bbox: Bounding box (x1, y1, x2, y2)
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._convert_bbox_to_z(bbox))
    
    def predict(self) -> np.ndarray:
        """
        Predict next state and return predicted bounding box.
        
        Returns:
            Predicted bbox (x1, y1, x2, y2)
        """
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        
        self.kf.predict()
        self.age += 1
        
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        
        self.history.append(self._convert_x_to_bbox(self.kf.x))
        return self.history[-1]
    
    def get_state(self) -> np.ndarray:
        """Get current bounding box estimate."""
        return self._convert_x_to_bbox(self.kf.x)
    
    @staticmethod
    def _convert_bbox_to_z(bbox: Tuple[float, float, float, float]) -> np.ndarray:
        """
        Convert bbox (x1, y1, x2, y2) to measurement format [x, y, s, r].
        x, y: center coordinates
        s: scale (area)
        r: aspect ratio
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h
        r = w / float(h) if h != 0 else 1.0
        return np.array([x, y, s, r]).reshape((4, 1))
    
    @staticmethod
    def _convert_x_to_bbox(x: np.ndarray) -> np.ndarray:
        """
        Convert state [x, y, s, r] to bbox format (x1, y1, x2, y2).
        """
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w if w != 0 else 1.0
        return np.array([
            x[0] - w / 2.0,
            x[1] - h / 2.0,
            x[0] + w / 2.0,
            x[1] + h / 2.0
        ]).flatten()


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of bounding boxes.
    
    Args:
        bboxes1: (N, 4) array of boxes
        bboxes2: (M, 4) array of boxes
        
    Returns:
        (N, M) array of IoU values
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    
    intersection = w * h
    
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    
    union = area1 + area2 - intersection
    
    iou = intersection / union
    
    return iou


class TemporalSpeciesVoter:
    """
    Stabilizes species predictions across video frames using majority voting.

    For each tracked animal (by track ID), maintains a history of the last N
    species predictions and returns the most common one. This prevents label
    flickering caused by frame-to-frame classification variance.

    Usage:
        voter = TemporalSpeciesVoter(window_size=10)
        stable_species = voter.vote(track_id=5, current_species="deer")
        # After 10 frames, returns the majority species across those frames
    """

    def __init__(self, window_size: int = 10):
        """
        Args:
            window_size: number of recent predictions to consider
        """
        self.window_size = window_size
        self.track_histories: dict = {}  # track_id -> deque of species strings

    def vote(self, track_id: int, current_species: str) -> str:
        """
        Record a prediction and return the majority-voted species.

        Args:
            track_id: DeepSORT track ID
            current_species: species predicted this frame

        Returns:
            Most common species in the recent history window
        """
        if track_id not in self.track_histories:
            self.track_histories[track_id] = deque(maxlen=self.window_size)

        self.track_histories[track_id].append(current_species)

        # Majority vote
        from collections import Counter
        counts = Counter(self.track_histories[track_id])
        return counts.most_common(1)[0][0]

    def get_confidence(self, track_id: int) -> float:
        """
        Returns how strongly the vote agrees (fraction of majority).

        E.g., if 8/10 predictions are "deer", returns 0.8.
        """
        if track_id not in self.track_histories:
            return 0.0

        from collections import Counter
        history = self.track_histories[track_id]
        if not history:
            return 0.0

        counts = Counter(history)
        top_count = counts.most_common(1)[0][1]
        return top_count / len(history)

    def cleanup(self, active_track_ids: set):
        """Remove histories for tracks that are no longer active."""
        dead_ids = set(self.track_histories.keys()) - active_track_ids
        for tid in dead_ids:
            del self.track_histories[tid]

    def reset(self):
        """Clear all history."""
        self.track_histories.clear()


class DeepSORT:
    """
    DeepSORT tracker for multi-object tracking.
    Simplified version focusing on IoU matching.
    Includes temporal species voting for label stabilization.
    """
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 0,
        iou_threshold: float = 0.3,
        enable_temporal_voting: bool = True,
        voting_window: int = 10,
    ):
        """
        Initialize DeepSORT tracker.
        
        Args:
            max_age: Maximum frames to keep alive a track without detections
            min_hits: Minimum detections before a track is confirmed
            iou_threshold: Minimum IoU for association
            enable_temporal_voting: Enable species label stabilization
            voting_window: Number of frames for majority voting
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        
        # Temporal species voting
        self.enable_temporal_voting = enable_temporal_voting
        self.species_voter = TemporalSpeciesVoter(window_size=voting_window) if enable_temporal_voting else None
        
        logger.info(
            f"DeepSORT initialized (max_age={max_age}, min_hits={min_hits}, "
            f"iou_threshold={iou_threshold}, temporal_voting={enable_temporal_voting})"
        )
    
    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of Detection objects
            
        Returns:
            List of Detection objects with track_id assigned
        """
        self.frame_count += 1
        
        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)
        
        # Remove invalid predictions
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        
        # Extract detection bboxes
        if len(detections) > 0:
            dets = np.array([det.bbox for det in detections])
        else:
            dets = np.empty((0, 4))
        
        # Associate detections to trackers
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_trackers(
            dets, trks
        )
        
        # Update matched trackers with assigned detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])
            # Assign track ID to detection
            detections[m[0]].track_id = self.trackers[m[1]].id
        
        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)
            detections[i].track_id = trk.id
        
        # Remove dead trackers
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        
        # Return only confirmed tracks
        confirmed_detections = []
        for det in detections:
            if det.track_id is not None:
                # Find tracker
                tracker = next((t for t in self.trackers if t.id == det.track_id), None)
                if tracker and (tracker.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                    # Apply temporal species voting
                    if self.species_voter and det.track_id is not None:
                        det.class_name = self.species_voter.vote(
                            det.track_id, det.class_name
                        )
                    confirmed_detections.append(det)
        
        # Cleanup dead tracks from voter
        if self.species_voter:
            active_ids = {trk.id for trk in self.trackers}
            self.species_voter.cleanup(active_ids)

        # Debug logging
        if confirmed_detections:
            track_info = [f"{d.class_name}(ID:{d.track_id})" for d in confirmed_detections]
            logger.debug(f"Tracker: {len(confirmed_detections)} confirmed tracks: {', '.join(track_info)}")
        
        return confirmed_detections

    def _associate_detections_to_trackers(
        self,
        detections: np.ndarray,
        trackers: np.ndarray
    ) -> Tuple[np.ndarray, List[int], List[int]]:
        """
        Assign detections to tracked objects using IoU.
        
        Returns:
            Tuple of (matches, unmatched_detections, unmatched_trackers)
        """
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), list(range(len(detections))), []
        
        # Compute IoU matrix
        iou_matrix = iou_batch(detections, trackers)
        
        # Use Hungarian algorithm for assignment
        if min(iou_matrix.shape) > 0:
            a = (iou_matrix > self.iou_threshold).astype(np.int32)
            if a.sum(1).max() == 1 and a.sum(0).max() == 1:
                matched_indices = np.stack(np.where(a), axis=1)
            else:
                # Hungarian algorithm
                row_ind, col_ind = linear_sum_assignment(-iou_matrix)
                matched_indices = np.stack([row_ind, col_ind], axis=1)
        else:
            matched_indices = np.empty((0, 2), dtype=int)
        
        # Filter out matched with low IoU
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                continue
            matches.append(m.reshape(1, 2))
        
        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.concatenate(matches, axis=0)
        
        # Get unmatched detections and trackers
        unmatched_detections = []
        for d in range(len(detections)):
            if d not in matches[:, 0]:
                unmatched_detections.append(d)
        
        unmatched_trackers = []
        for t in range(len(trackers)):
            if t not in matches[:, 1]:
                unmatched_trackers.append(t)
        
        return matches, unmatched_detections, unmatched_trackers
    
    def get_active_tracks(self) -> List[int]:
        """Get list of active track IDs."""
        return [trk.id for trk in self.trackers if trk.time_since_update < 1]
    
    def reset(self):
        """Reset tracker state."""
        self.trackers.clear()
        self.frame_count = 0
        KalmanBoxTracker.count = 0
        if self.species_voter:
            self.species_voter.reset()
        logger.info("Tracker reset")


if __name__ == "__main__":
    # Test tracker
    logger.info("Testing DeepSORT Tracker")
    
    # Create tracker
    tracker = DeepSORT(max_age=30, min_hits=3, iou_threshold=0.3)
    
    # Create dummy detections
    from ..detection import Detection
    
    det1 = Detection(bbox=(100, 100, 200, 200), confidence=0.9, class_id=0, class_name="Deer")
    det2 = Detection(bbox=(300, 300, 400, 400), confidence=0.85, class_id=1, class_name="Fox")
    
    # Frame 1
    tracked = tracker.update([det1, det2])
    print(f"\nFrame 1: {len(tracked)} tracked objects")
    for det in tracked:
        print(f"  Track ID {det.track_id}: {det.class_name}")
    
    # Frame 2 (slightly moved)
    det1_moved = Detection(bbox=(105, 105, 205, 205), confidence=0.9, class_id=0, class_name="Deer")
    det2_moved = Detection(bbox=(305, 305, 405, 405), confidence=0.85, class_id=1, class_name="Fox")
    
    tracked = tracker.update([det1_moved, det2_moved])
    print(f"\nFrame 2: {len(tracked)} tracked objects")
    for det in tracked:
        print(f"  Track ID {det.track_id}: {det.class_name}")
    
    logger.info("Tracker test completed")
