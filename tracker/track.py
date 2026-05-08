"""
Track data structures for multi-object tracking.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from collections import deque
import numpy as np


class TrackState(Enum):
    """Track state."""
    NEW = 0        # Newly created track
    TRACKED = 1    # Actively tracked
    LOST = 2       # Temporarily lost (occlusion, etc.)
    REMOVED = 3    # Removed from tracking


@dataclass
class Track:
    """
    Single track object.

    Attributes:
        id: Unique track ID
        bbox: Current bounding box (x1, y1, x2, y2)
        confidence: Detection confidence
        state: Current track state
        age: Number of frames since creation
        hit_streak: Number of consecutive frames with detection
        lost_frames: Number of consecutive frames without detection
        trajectory: History of center points for visualization
        kalman_filter: Kalman filter for motion prediction
    """
    id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    state: TrackState = TrackState.NEW
    age: int = 0
    hit_streak: int = 0
    lost_frames: int = 0
    trajectory: deque = field(default_factory=lambda: deque(maxlen=20))
    kalman_filter: Optional['KalmanFilter'] = None

    @property
    def center(self) -> Tuple[int, int]:
        """Get center of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def width(self) -> int:
        """Get width of bounding box."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        """Get height of bounding box."""
        return self.bbox[3] - self.bbox[1]

    @property
    def tlwh(self) -> np.ndarray:
        """Get bounding box in top-left-width-height format."""
        return np.array([
            self.bbox[0],
            self.bbox[1],
            self.width,
            self.height,
        ])

    def update_trajectory(self) -> None:
        """Add current center to trajectory history."""
        self.trajectory.append(self.center)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "state": self.state.name,
            "age": self.age,
            "hit_streak": self.hit_streak,
        }


class KalmanFilter:
    """
    Kalman filter for track motion prediction.

    Motion Model:
    - State: [x, y, w, h, vx, vy, vw, vh]
    - Uses constant velocity model
    - Tuned for drone motion (relatively smooth but can change direction)

    Why Kalman Filter for Drone Tracking:
    --------------------------------------
    1. Predicts object position during temporary occlusions
    2. Smooths jittery detections
    3. Handles camera motion by tracking velocity
    4. Enables data association with predicted positions
    """

    def __init__(
        self,
        std_weight_position: float = 0.1,
        std_weight_velocity: float = 0.05,
    ):
        """
        Initialize Kalman filter.

        Args:
            std_weight_position: Weight for position uncertainty
            std_weight_velocity: Weight for velocity uncertainty
        """
        # State dimension: [x, y, w, h, vx, vy, vw, vh]
        self.dim_x = 8
        self.dim_z = 4  # Measurement: [x, y, w, h]

        # State transition matrix (constant velocity model)
        self.F = np.eye(self.dim_x)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # Position += velocity

        # Measurement matrix (we observe position and size)
        self.H = np.zeros((self.dim_z, self.dim_x))
        for i in range(4):
            self.H[i, i] = 1.0

        # State covariance
        self.P = np.eye(self.dim_x) * 100.0

        # Process noise covariance
        self.Q = np.eye(self.dim_x)
        self.Q[4:, 4:] *= 0.01  # Less uncertainty in velocity changes

        # Measurement noise covariance
        self.R = np.eye(self.dim_z)

        # State
        self.x = np.zeros(self.dim_x)

        self.std_weight_position = std_weight_position
        self.std_weight_velocity = std_weight_velocity

    def initiate(self, bbox: Tuple[int, int, int, int]) -> None:
        """
        Initialize filter with first measurement.

        Args:
            bbox: Initial bounding box (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        # Initialize state
        self.x[0] = x1 + w / 2  # Center x
        self.x[1] = y1 + h / 2  # Center y
        self.x[2] = w
        self.x[3] = h
        self.x[4:] = 0.0  # Velocity starts at 0

        # Initialize covariance with measurement uncertainty
        std_pos = (w + h) / 2 * self.std_weight_position
        std_vel = (w + h) / 2 * self.std_weight_velocity

        self.P = np.diag([
            std_pos ** 2, std_pos ** 2, std_pos ** 2, std_pos ** 2,
            std_vel ** 2, std_vel ** 2, std_vel ** 2, std_vel ** 2,
        ])

    def predict(self) -> np.ndarray:
        """
        Predict next state.

        Returns:
            Predicted state
        """
        # State prediction
        self.x = self.F @ self.x

        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.x

    def update(self, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Update with new measurement.

        Args:
            bbox: New bounding box (x1, y1, x2, y2)

        Returns:
            Updated state
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        # Measurement
        z = np.array([x1 + w / 2, y1 + h / 2, w, h])

        # Measurement noise (based on object size)
        std = (w + h) / 2 * self.std_weight_position
        self.R = np.diag([std ** 2, std ** 2, std ** 2, std ** 2])

        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update state
        y = z - self.H @ self.x
        self.x = self.x + K @ y

        # Update covariance
        I_KH = np.eye(self.dim_x) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        return self.x

    def predicted_bbox(self) -> Tuple[int, int, int, int]:
        """
        Get predicted bounding box.

        Returns:
            Predicted bounding box (x1, y1, x2, y2)
        """
        cx, cy, w, h = self.x[:4]

        # Ensure valid dimensions (width and height >= 1)
        w = max(w, 1.0)
        h = max(h, 1.0)

        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)

        # Ensure valid box (x2 > x1, y2 > y1)
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))

    def current_bbox(self) -> Tuple[int, int, int, int]:
        """
        Get current bounding box (without prediction).

        Returns:
            Current bounding box (x1, y1, x2, y2)
        """
        cx, cy, w, h = self.x[:4]

        # Ensure valid dimensions
        w = max(w, 1.0)
        h = max(h, 1.0)

        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)

        # Ensure valid box
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))
