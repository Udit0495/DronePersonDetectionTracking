"""
Video processing utilities.
"""

import cv2
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np


def get_video_info(video_path: str) -> dict:
    """
    Get video information.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)

    info = {
        "fps": int(cap.get(cv2.CAP_PROP_FPS)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }

    cap.release()
    return info


class VideoWriter:
    """Context manager for writing videos."""

    def __init__(
        self,
        output_path: str,
        fps: int = 30,
        frame_size: Optional[Tuple[int, int]] = None,
        fourcc: str = "mp4v",
    ):
        """
        Initialize video writer.

        Args:
            output_path: Output video path
            fps: Frames per second
            frame_size: Frame size (width, height)
            fourcc: FourCC codec code
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.frame_size = frame_size
        self.fourcc = fourcc
        self.writer: Optional[cv2.VideoWriter] = None

        # Create output directory
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        self.release()

    def write_frame(self, frame: np.ndarray) -> None:
        """
        Write a frame to the video.

        Args:
            frame: Frame to write (numpy array)
        """
        if self.writer is None:
            # Initialize writer with first frame size
            height, width = frame.shape[:2]
            self.frame_size = (width, height)
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
            self.writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                self.frame_size,
            )

        self.writer.write(frame)

    def release(self) -> None:
        """Release video writer."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class ImageSequenceReader:
    """Reader for image sequences (like VisDrone)."""

    def __init__(
        self,
        sequence_dir: str,
        start_frame: int = 0,
        end_frame: int = -1,
        file_pattern: str = "*.jpg",
    ):
        """
        Initialize image sequence reader.

        Args:
            sequence_dir: Directory containing images
            start_frame: Starting frame index
            end_frame: Ending frame index (-1 for all frames)
            file_pattern: File pattern to match
        """
        self.sequence_dir = Path(sequence_dir)
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.file_pattern = file_pattern

        # Get sorted list of image files
        self.image_files = sorted(self.sequence_dir.glob(file_pattern))

        # Apply frame range
        if end_frame == -1:
            self.image_files = self.image_files[start_frame:]
        else:
            self.image_files = self.image_files[start_frame:end_frame]

        self.current_idx = 0

    @property
    def frame_count(self) -> int:
        """Total number of frames."""
        return len(self.image_files)

    def __len__(self) -> int:
        """Total number of frames."""
        return len(self.image_files)

    def __iter__(self):
        """Iterate over frames."""
        return self

    def __next__(self) -> Tuple[np.ndarray, str]:
        """Get next frame."""
        if self.current_idx >= len(self.image_files):
            raise StopIteration

        frame = self.read_frame(self.current_idx)
        filename = self.image_files[self.current_idx].name
        self.current_idx += 1
        return frame, filename

    def read_frame(self, idx: int) -> np.ndarray:
        """
        Read frame at index.

        Args:
            idx: Frame index

        Returns:
            Frame as numpy array
        """
        if idx < 0 or idx >= len(self.image_files):
            raise IndexError(f"Frame index {idx} out of range [0, {len(self.image_files)})")

        return cv2.imread(str(self.image_files[idx]))

    def get_frame_size(self) -> Tuple[int, int]:
        """
        Get frame size from first image.

        Returns:
            Tuple of (width, height)
        """
        if len(self.image_files) == 0:
            raise ValueError("No frames in sequence")

        img = cv2.imread(str(self.image_files[0]))
        height, width = img.shape[:2]
        return width, height

    def reset(self) -> None:
        """Reset to beginning of sequence."""
        self.current_idx = 0
