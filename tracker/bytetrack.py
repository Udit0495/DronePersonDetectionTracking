"""
ByteTrack implementation for multi-object tracking.

Why ByteTrack:
--------------
ByteTrack is chosen for drone person tracking because:

1. **High-Threshold Matching**: Only uses high-confidence detections for
   track initiation, reducing false positive tracks from noisy detections.

2. **Low-Threshold Recovery**: Uses low-confidence detections to recover
   lost tracks, handling occlusions and appearance changes.

3. **Simple Association**: Uses only IoU (Intersection over Union) for
   data association, making it fast and suitable for real-time.

4. **No Appearance Model**: Avoids the computational overhead of ReID
   features while still maintaining good tracking performance.

5. **ID Switch Reduction**: The two-stage matching strategy significantly
   reduces ID switches compared to traditional SORT.

Drone-Specific Optimizations:
-----------------------------
1. Relaxed IoU thresholds for moving camera scenarios
2. Adaptive track buffering for occlusion handling
3. Motion compensation through Kalman filter velocity prediction
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.optimize import linear_sum_assignment
import logging

from .track import Track, TrackState, KalmanFilter

logger = logging.getLogger(__name__)


# Simple detection data class for tracker input
class Detection:
    """Detection result for tracker input."""
    def __init__(self, bbox: Tuple[int, int, int, int], confidence: float, class_id: int = 0):
        self.bbox = bbox  # x1, y1, x2, y2
        self.confidence = confidence
        self.class_id = class_id


def iou_batch(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
) -> np.ndarray:
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes1: Array of boxes (N, 4) in [x1, y1, x2, y2] format
        boxes2: Array of boxes (M, 4) in [x1, y1, x2, y2] format

    Returns:
        IoU matrix (N, M)
    """
    # Ensure boxes have valid coordinates
    boxes1 = np.array(boxes1)
    boxes2 = np.array(boxes2)

    # Clip boxes to ensure x2 > x1 and y2 > y1
    boxes1[:, 2] = np.maximum(boxes1[:, 2], boxes1[:, 0] + 1)
    boxes1[:, 3] = np.maximum(boxes1[:, 3], boxes1[:, 1] + 1)
    boxes2[:, 2] = np.maximum(boxes2[:, 2], boxes2[:, 0] + 1)
    boxes2[:, 3] = np.maximum(boxes2[:, 3], boxes2[:, 1] + 1)

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])  # (N, M, 2)
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])  # (N, M, 2)

    wh = np.clip(rb - lt, 0, None)  # (N, M, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N, M)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])  # (N,)
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])  # (M,)

    union = area1[:, None] + area2[None, :] - inter

    # Handle division by zero
    iou = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
    return iou


class BYTETracker:
    """
    ByteTrack: Multi-Object Tracking by Associating Every Detection Box.

    This is a simplified implementation optimized for drone tracking.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        proximity_thresh: float = 0.5,
        min_track_length: int = 3,
        max_age: int = 30,
        std_weight_position: float = 0.1,
        std_weight_velocity: float = 0.05,
    ):
        """
        Initialize ByteTracker.

        Args:
            track_thresh: Threshold for track confirmation
            track_buffer: Buffer size for track maintenance
            match_thresh: IoU threshold for first-stage matching
            proximity_thresh: IoU threshold for second-stage matching
            min_track_length: Minimum track length for output
            max_age: Maximum age before removing lost track
            std_weight_position: Position uncertainty weight for Kalman
            std_weight_velocity: Velocity uncertainty weight for Kalman
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.proximity_thresh = proximity_thresh
        self.min_track_length = min_track_length
        self.max_age = max_age

        # Track management
        self.tracks: List[Track] = []
        self.next_id = 0

        # Kalman filter parameters
        self.std_weight_position = std_weight_position
        self.std_weight_velocity = std_weight_velocity

        # Frame count
        self.frame_count = 0

    def update(
        self,
        detections: List[Detection],
    ) -> List[Track]:
        """
        Update tracks with new detections.

        Args:
            detections: List of detections for current frame

        Returns:
            List of active tracks
        """
        self.frame_count += 1

        # Separate detections by confidence
        high_conf_dets = [d for d in detections if d.confidence >= self.track_thresh]
        low_conf_dets = [d for d in detections if d.confidence < self.track_thresh]

        # Convert to arrays
        high_conf_boxes = np.array([d.bbox for d in high_conf_dets]) if high_conf_dets else np.empty((0, 4))
        low_conf_boxes = np.array([d.bbox for d in low_conf_dets]) if low_conf_dets else np.empty((0, 4))

        # Get active and lost tracks
        tracked_tracks = [t for t in self.tracks if t.state == TrackState.TRACKED]
        lost_tracks = [t for t in self.tracks if t.state == TrackState.LOST]

        # Predict all tracks
        for track in self.tracks:
            if track.kalman_filter is not None:
                track.kalman_filter.predict()

        # First stage: Match high-confidence detections to tracked tracks
        (
            tracked_tracks,
            lost_tracks,
            high_conf_dets,
            high_conf_boxes,
        ) = self._match_tracks_to_detections(
            tracked_tracks,
            lost_tracks,
            high_conf_dets,
            high_conf_boxes,
            thresh=self.match_thresh,
        )

        # Second stage: Match remaining detections to lost tracks
        (
            lost_tracks,
            remaining_dets,
            remaining_boxes,
        ) = self._match_lost_tracks(
            lost_tracks,
            high_conf_dets,
            high_conf_boxes,
            thresh=self.proximity_thresh,
        )

        # Third stage: Match low-confidence detections to remaining lost tracks
        (
            lost_tracks,
            _,
            _,
        ) = self._match_lost_tracks(
            lost_tracks,
            low_conf_dets,
            low_conf_boxes,
            thresh=self.proximity_thresh * 0.5,
        )

        # Initialize new tracks for unmatched detections
        for det in remaining_dets:
            self._init_track(det)

        # Update track states and remove old tracks
        self._update_track_states()

        # Return confirmed tracks
        return [
            t for t in self.tracks
            if t.state == TrackState.TRACKED and t.hit_streak >= self.min_track_length
        ]

    def _match_tracks_to_detections(
        self,
        tracked_tracks: List[Track],
        lost_tracks: List[Track],
        detections: List[Detection],
        boxes: np.ndarray,
        thresh: float,
    ) -> Tuple[List[Track], List[Track], List[Detection], np.ndarray]:
        """
        Match tracked tracks to detections.

        Returns:
            Tuple of (updated_tracked, updated_lost, unmatched_detections, unmatched_boxes)
        """
        if not tracked_tracks or len(boxes) == 0:
            return tracked_tracks, lost_tracks, detections, boxes

        # Get predicted boxes
        track_boxes = np.array([t.kalman_filter.predicted_bbox() for t in tracked_tracks])

        # Compute IoU
        iou_matrix = iou_batch(track_boxes, boxes)

        # Hungarian algorithm for assignment
        track_indices, det_indices = linear_sum_assignment(-iou_matrix)

        # Filter by threshold
        matched_indices = []
        for t_idx, d_idx in zip(track_indices, det_indices):
            if iou_matrix[t_idx, d_idx] >= thresh:
                matched_indices.append((t_idx, d_idx))

        # Update matched tracks
        unmatched_track_indices = set(range(len(tracked_tracks)))
        unmatched_det_indices = set(range(len(detections)))

        for t_idx, d_idx in matched_indices:
            track = tracked_tracks[t_idx]
            det = detections[d_idx]

            # Update track
            self._update_track(track, det)

            unmatched_track_indices.discard(t_idx)
            unmatched_det_indices.discard(d_idx)

        # Mark unmatched tracks as lost
        for t_idx in unmatched_track_indices:
            track = tracked_tracks[t_idx]
            track.state = TrackState.LOST
            track.lost_frames += 1
            lost_tracks.append(track)

        # Return unmatched
        unmatched_tracks = [tracked_tracks[i] for i in range(len(tracked_tracks))
                           if i not in unmatched_track_indices]
        unmatched_detections = [detections[i] for i in range(len(detections))
                               if i in unmatched_det_indices]
        unmatched_boxes = boxes[list(unmatched_det_indices)] if len(unmatched_det_indices) > 0 else np.empty((0, 4))

        return unmatched_tracks, lost_tracks, unmatched_detections, unmatched_boxes

    def _match_lost_tracks(
        self,
        lost_tracks: List[Track],
        detections: List[Detection],
        boxes: np.ndarray,
        thresh: float,
    ) -> Tuple[List[Track], List[Detection], np.ndarray]:
        """
        Match lost tracks to detections.

        Returns:
            Tuple of (updated_lost, unmatched_detections, unmatched_boxes)
        """
        if not lost_tracks or len(boxes) == 0:
            return lost_tracks, detections, boxes

        # Get predicted boxes
        track_boxes = np.array([t.kalman_filter.predicted_bbox() for t in lost_tracks])

        # Compute IoU
        iou_matrix = iou_batch(track_boxes, boxes)

        # Hungarian algorithm
        track_indices, det_indices = linear_sum_assignment(-iou_matrix)

        # Filter by threshold
        matched_indices = []
        for t_idx, d_idx in zip(track_indices, det_indices):
            if iou_matrix[t_idx, d_idx] >= thresh:
                matched_indices.append((t_idx, d_idx))

        # Update matched tracks
        unmatched_track_indices = set(range(len(lost_tracks)))
        unmatched_det_indices = set(range(len(detections)))

        for t_idx, d_idx in matched_indices:
            track = lost_tracks[t_idx]
            det = detections[d_idx]

            # Re-activate track
            self._update_track(track, det)
            track.state = TrackState.TRACKED
            track.lost_frames = 0

            unmatched_track_indices.discard(t_idx)
            unmatched_det_indices.discard(d_idx)

        # Keep only unmatched lost tracks
        remaining_lost = [lost_tracks[i] for i in range(len(lost_tracks))
                         if i in unmatched_track_indices]
        unmatched_detections = [detections[i] for i in range(len(detections))
                               if i in unmatched_det_indices]
        unmatched_boxes = boxes[list(unmatched_det_indices)] if len(unmatched_det_indices) > 0 else np.empty((0, 4))

        return remaining_lost, unmatched_detections, unmatched_boxes

    def _init_track(self, detection: Detection) -> None:
        """Initialize a new track from detection."""
        kalman = KalmanFilter(
            std_weight_position=self.std_weight_position,
            std_weight_velocity=self.std_weight_velocity,
        )
        kalman.initiate(detection.bbox)

        track = Track(
            id=self.next_id,
            bbox=detection.bbox,
            confidence=detection.confidence,
            state=TrackState.TRACKED,  # Direct to TRACKED since created from detection
            kalman_filter=kalman,
            hit_streak=1,  # First detection counts as streak
        )
        track.update_trajectory()
        track.age = 1  # First frame

        self.tracks.append(track)
        self.next_id += 1

    def _update_track(self, track: Track, detection: Detection) -> None:
        """Update track with new detection."""
        if track.kalman_filter is not None:
            track.kalman_filter.update(detection.bbox)
            track.bbox = track.kalman_filter.current_bbox()
        else:
            track.bbox = detection.bbox

        track.confidence = detection.confidence
        track.hit_streak += 1
        track.lost_frames = 0
        track.age += 1
        track.update_trajectory()

        if track.state == TrackState.NEW:
            track.state = TrackState.TRACKED

    def _update_track_states(self) -> None:
        """Update track states and remove old tracks."""
        alive_tracks = []

        for track in self.tracks:
            # Increment age
            track.age += 1

            # Remove tracks that have been lost too long
            if track.lost_frames > self.max_age:
                continue

            # Update state based on recent detections
            if track.state == TrackState.TRACKED and track.lost_frames > 0:
                track.state = TrackState.LOST

            alive_tracks.append(track)

        self.tracks = alive_tracks

    def get_track_count(self) -> int:
        """Get total number of tracks."""
        return len(self.tracks)

    def get_active_track_count(self) -> int:
        """Get number of actively tracked objects."""
        return sum(1 for t in self.tracks if t.state == TrackState.TRACKED)
