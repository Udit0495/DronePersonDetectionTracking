"""
Camera motion compensation using optical flow.

Why Camera Motion Compensation for Drone Footage:
-------------------------------------------------
Drone footage presents unique challenges for tracking:

1. **Ego-Motion**: The drone is constantly moving, causing global scene motion
2. **Vibration**: Drone motors create high-frequency jitter
3. **Variable Speed**: Drones can accelerate, decelerate, and change direction
4. **Rotation**: Camera can pan, tilt, and roll during flight

Without motion compensation, these effects can:
- Cause false detections from background motion
- Break track continuity during rapid movements
- Create false track associations due to camera shift

Our Approach:
-------------
We use a lightweight optical flow approach to:
1. Estimate global motion between frames
2. Compensate for this motion in the tracker
3. Stabilize the coordinate system for consistent tracking

The method is designed to be:
- Fast: Uses sparse optical flow on a grid
- Lightweight: Minimal memory footprint
- Robust: Handles large motions with multi-scale processing
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from collections import deque
import logging

logger = logging.getLogger(__name__)


class OpticalFlowCompensator:
    """
    Camera motion compensation using sparse optical flow.

    Uses a grid-based sparse optical flow approach for efficiency.
    """

    def __init__(
        self,
        grid_size: int = 20,
        flow_threshold: float = 2.0,
        smoothing_window: int = 5,
        use_global_motion: bool = True,
        inlier_threshold: float = 3.0,
    ):
        """
        Initialize optical flow compensator.

        Args:
            grid_size: Size of grid cells for flow computation (pixels)
            flow_threshold: Minimum flow magnitude to consider as motion
            smoothing_window: Window size for temporal smoothing
            use_global_motion: Whether to use global motion estimation
            inlier_threshold: Threshold for RANSAC inlier classification
        """
        self.grid_size = grid_size
        self.flow_threshold = flow_threshold
        self.smoothing_window = smoothing_window
        self.use_global_motion = use_global_motion
        self.inlier_threshold = inlier_threshold

        # History for temporal smoothing
        self.motion_history = deque(maxlen=smoothing_window)

        # Previous frame for flow computation
        self.prev_frame: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None

        # Previous grid points
        self.prev_points: Optional[np.ndarray] = None

        # Motion statistics
        self.total_dx = 0.0
        self.total_dy = 0.0

    def estimate_motion(
        self,
        frame: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Estimate camera motion between frames.

        Args:
            frame: Current frame (BGR)

        Returns:
            Tuple of (dx, dy) global motion in pixels
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0, 0.0

        # Get grid points for sparse flow
        if self.prev_points is None:
            self._initialize_grid(gray.shape)

        # Compute sparse optical flow
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        # Filter valid points
        valid_mask = status.flatten() == 1
        if valid_mask.sum() < 10:
            # Not enough valid points, reset
            self.prev_gray = gray
            self._initialize_grid(gray.shape)
            return 0.0, 0.0

        prev_valid = self.prev_points[valid_mask]  # Shape: (N, 1, 2)
        curr_valid = curr_points[valid_mask]  # Shape: (N, 1, 2)

        # Calculate flow vectors - reshape to (N, 2)
        flow_vectors = (curr_valid - prev_valid).reshape(-1, 2)

        # Estimate global motion using median (robust to outliers)
        if self.use_global_motion:
            dx = np.median(flow_vectors[:, 0])
            dy = np.median(flow_vectors[:, 1])
        else:
            dx = np.mean(flow_vectors[:, 0])
            dy = np.mean(flow_vectors[:, 1])

        # Apply temporal smoothing
        smoothed_dx, smoothed_dy = self._smooth_motion(dx, dy)

        # Update state
        self.prev_gray = gray

        # Track points for next iteration
        # Use current valid points as previous for next frame
        # but re-project them to maintain grid structure
        self.prev_points = self._project_points(curr_valid, gray.shape)

        self.total_dx += smoothed_dx
        self.total_dy += smoothed_dy

        return smoothed_dx, smoothed_dy

    def _initialize_grid(self, shape: Tuple[int, int]) -> None:
        """Initialize grid points for optical flow."""
        h, w = shape[:2]
        points = []

        for y in range(self.grid_size // 2, h, self.grid_size):
            for x in range(self.grid_size // 2, w, self.grid_size):
                points.append([x, y])

        self.prev_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    def _project_points(
        self,
        points: np.ndarray,
        shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Project points back to grid structure.

        Args:
            points: Current points
            shape: Image shape

        Returns:
            Projected points for next iteration
        """
        h, w = shape[:2]
        projected = []

        for point in points:
            x, y = point.ravel()

            # Clamp to image bounds
            x = max(5, min(w - 5, x))
            y = max(5, min(h - 5, y))

            projected.append([x, y])

        return np.array(projected, dtype=np.float32).reshape(-1, 1, 2)

    def _smooth_motion(
        self,
        dx: float,
        dy: float,
    ) -> Tuple[float, float]:
        """
        Apply temporal smoothing to motion estimate.

        Args:
            dx: Current motion in x
            dy: Current motion in y

        Returns:
            Smoothed motion
        """
        self.motion_history.append((dx, dy))

        if len(self.motion_history) < 2:
            return dx, dy

        # Compute weighted average (more recent = higher weight)
        weights = np.linspace(0.5, 1.0, len(self.motion_history))
        weights /= weights.sum()

        motions = np.array(self.motion_history)
        smoothed_dx = np.dot(motions[:, 0], weights)
        smoothed_dy = np.dot(motions[:, 1], weights)

        return smoothed_dx, smoothed_dy

    def compensate_bbox(
        self,
        bbox: Tuple[int, int, int, int],
        dx: float,
        dy: float,
    ) -> Tuple[int, int, int, int]:
        """
        Compensate bounding box for camera motion.

        Args:
            bbox: Bounding box (x1, y1, x2, y2)
            dx: Motion in x
            dy: Motion in y

        Returns:
            Compensated bounding box
        """
        x1, y1, x2, y2 = bbox

        # Subtract motion to compensate
        return (
            int(x1 - dx),
            int(y1 - dy),
            int(x2 - dx),
            int(y2 - dy),
        )

    def compensate_point(
        self,
        point: Tuple[int, int],
        dx: float,
        dy: float,
    ) -> Tuple[int, int]:
        """
        Compensate point for camera motion.

        Args:
            point: Point (x, y)
            dx: Motion in x
            dy: Motion in y

        Returns:
            Compensated point
        """
        x, y = point
        return (int(x - dx), int(y - dy))

    def reset(self) -> None:
        """Reset compensator state."""
        self.prev_frame = None
        self.prev_gray = None
        self.prev_points = None
        self.motion_history.clear()
        self.total_dx = 0.0
        self.total_dy = 0.0

    def get_motion_magnitude(self) -> float:
        """Get total motion magnitude."""
        return np.sqrt(self.total_dx ** 2 + self.total_dy ** 2)

    def create_flow_visualization(
        self,
        frame: np.ndarray,
        step: int = 10,
    ) -> np.ndarray:
        """
        Create visualization of optical flow.

        Args:
            frame: Current frame
            step: Step size for drawing arrows

        Returns:
            Frame with flow visualization
        """
        vis_frame = frame.copy()

        if self.prev_gray is None or len(self.motion_history) == 0:
            return vis_frame

        h, w = frame.shape[:2]

        # Draw a grid of flow vectors
        dx, dy = self.motion_history[-1] if self.motion_history else (0, 0)

        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                end_x = int(x + dx * 5)  # Scale for visibility
                end_y = int(y + dy * 5)

                cv2.arrowedLine(
                    vis_frame,
                    (x, y),
                    (end_x, end_y),
                    (0, 255, 0),
                    1,
                    tipLength=0.3,
                )

        return vis_frame


class StabilizedCoordinateSystem:
    """
    Maintains a stabilized coordinate system using motion compensation.

    This class accumulates motion over time and provides transformations
    to map between stabilized and original image coordinates.
    """

    def __init__(self, buffer_size: int = 100):
        """
        Initialize stabilized coordinate system.

        Args:
            buffer_size: Maximum number of motion vectors to store
        """
        self.motion_buffer = deque(maxlen=buffer_size)
        self.accumulated_x = 0.0
        self.accumulated_y = 0.0

    def update(self, dx: float, dy: float) -> None:
        """Update with new motion measurement."""
        self.motion_buffer.append((dx, dy))
        self.accumulated_x += dx
        self.accumulated_y += dy

    def to_stabilized(
        self,
        x: float,
        y: float,
    ) -> Tuple[float, float]:
        """
        Convert image coordinates to stabilized coordinates.

        Args:
            x: Image x coordinate
            y: Image y coordinate

        Returns:
            Stabilized (x, y)
        """
        return (x + self.accumulated_x, y + self.accumulated_y)

    def to_image(
        self,
        x: float,
        y: float,
    ) -> Tuple[float, float]:
        """
        Convert stabilized coordinates to image coordinates.

        Args:
            x: Stabilized x coordinate
            y: Stabilized y coordinate

        Returns:
            Image (x, y)
        """
        return (x - self.accumulated_x, y - self.accumulated_y)

    def reset(self) -> None:
        """Reset coordinate system."""
        self.motion_buffer.clear()
        self.accumulated_x = 0.0
        self.accumulated_y = 0.0

    def get_total_motion(self) -> Tuple[float, float]:
        """Get total accumulated motion."""
        return (self.accumulated_x, self.accumulated_y)
