"""
Visualization utilities for tracking results.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class Detection:
    """Detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int = 0


@dataclass
class Track:
    """Track information."""
    id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    trajectory: deque
    age: int = 0
    hit_streak: int = 0

    @property
    def center(self) -> Tuple[int, int]:
        """Get center of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class Visualizer:
    """Visualizer for detection and tracking results."""

    def __init__(
        self,
        show_fps: bool = True,
        show_confidence: bool = True,
        trajectory_length: int = 20,
        box_color: Tuple[int, int, int] = (0, 255, 0),
        text_color: Tuple[int, int, int] = (255, 255, 255),
        trajectory_color: Tuple[int, int, int] = (255, 0, 0),
        box_thickness: int = 2,
        text_thickness: int = 1,
    ):
        """
        Initialize visualizer.

        Args:
            show_fps: Whether to show FPS overlay
            show_confidence: Whether to show confidence scores
            trajectory_length: Length of trajectory tail
            box_color: Bounding box color (BGR)
            text_color: Text color (BGR)
            trajectory_color: Trajectory color (BGR)
            box_thickness: Bounding box line thickness
            text_thickness: Text line thickness
        """
        self.show_fps = show_fps
        self.show_confidence = show_confidence
        self.trajectory_length = trajectory_length
        self.box_color = box_color
        self.text_color = text_color
        self.trajectory_color = trajectory_color
        self.box_thickness = box_thickness
        self.text_thickness = text_thickness

        # Color palette for track IDs
        self.color_palette = self._generate_color_palette(100)

    def _generate_color_palette(self, n_colors: int) -> np.ndarray:
        """Generate distinct colors for track IDs."""
        colors = []
        for i in range(n_colors):
            hue = (i * 137.508) % 360  # Golden angle approximation
            color = self._hsv_to_bgr(hue, 0.8, 0.9)
            colors.append(color)
        return np.array(colors, dtype=np.uint8)

    def _hsv_to_bgr(self, h: float, s: float, v: float) -> Tuple[int, int, int]:
        """Convert HSV to BGR."""
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(h / 360, s, v)
        return int(b * 255), int(g * 255), int(r * 255)

    def get_color_for_track(self, track_id: int) -> Tuple[int, int, int]:
        """Get color for track ID."""
        idx = track_id % len(self.color_palette)
        return tuple(map(int, self.color_palette[idx]))

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """
        Draw detection boxes on frame.

        Args:
            frame: Input frame
            detections: List of detections

        Returns:
            Frame with drawn detections
        """
        frame = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.box_color

            # Draw box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                self.box_thickness,
            )

            # Draw label
            if self.show_confidence:
                label = f"Person {det.confidence:.2f}"
            else:
                label = "Person"

            self._draw_label(frame, label, (x1, y1 - 5), color)

        return frame

    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """
        Draw tracks with trajectories on frame.

        Args:
            frame: Input frame
            tracks: List of tracks
            fps: Optional FPS for overlay

        Returns:
            Frame with drawn tracks
        """
        frame = frame.copy()

        for track in tracks:
            color = self.get_color_for_track(track.id)
            x1, y1, x2, y2 = track.bbox

            # Draw trajectory
            if len(track.trajectory) > 1:
                points = list(track.trajectory)
                for i in range(len(points) - 1):
                    # Fade effect based on position in trajectory
                    alpha = (i + 1) / len(points)
                    thickness = max(1, int(self.box_thickness * alpha))
                    cv2.line(
                        frame,
                        points[i],
                        points[i + 1],
                        color,
                        thickness,
                    )

            # Draw box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                self.box_thickness,
            )

            # Draw label with track ID
            if self.show_confidence:
                label = f"ID:{track.id} {track.confidence:.2f}"
            else:
                label = f"ID:{track.id}"

            self._draw_label(frame, label, (x1, y1 - 5), color)

        # Draw FPS overlay
        if self.show_fps and fps is not None:
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(
                frame,
                fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

        return frame

    def _draw_label(
        self,
        frame: np.ndarray,
        label: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int],
    ) -> None:
        """
        Draw label with background.

        Args:
            frame: Frame to draw on
            label: Label text
            position: Position (x, y)
            color: Text color
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = self.text_thickness

        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )

        # Draw background
        x, y = position
        cv2.rectangle(
            frame,
            (x, y - text_height - baseline - 5),
            (x + text_width + 5, y + baseline),
            color,
            -1,
        )

        # Draw text
        cv2.putText(
            frame,
            label,
            (x + 2, y - baseline - 2),
            font,
            font_scale,
            self.text_color,
            thickness,
        )

    def create_side_by_side(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        labels: Tuple[str, str] = ("Original", "Tracked"),
    ) -> np.ndarray:
        """
        Create side-by-side comparison.

        Args:
            frame1: First frame
            frame2: Second frame
            labels: Labels for each frame

        Returns:
            Side-by-side image
        """
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]

        # Resize to same height
        target_height = max(h1, h2)
        if h1 != target_height:
            frame1 = cv2.resize(frame1, (int(w1 * target_height / h1), target_height))
        if h2 != target_height:
            frame2 = cv2.resize(frame2, (int(w2 * target_height / h2), target_height))

        # Concatenate
        result = np.hstack([frame1, frame2])

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(result, labels[0], (10, 30), font, 1, (0, 255, 0), 2)
        cv2.putText(result, labels[1], (frame1.shape[1] + 10, 30), font, 1, (0, 255, 0), 2)

        return result
