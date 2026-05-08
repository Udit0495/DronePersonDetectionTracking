"""
SAHI (Slicing Aided Hyper Inference) wrapper for small object detection.

Why SAHI for Drone Footage:
---------------------------
Small objects (<32px) are a major challenge in aerial surveillance.
Standard object detectors often miss these objects because:

1. The effective receptive field at high-level feature maps may be too large
2. Downsampling reduces the spatial resolution of small objects
3. Objects can fall between anchor boxes or sampling points

SAHI addresses these issues by:
1. Slicing the image into smaller overlapping regions
2. Running detection on each slice at the original resolution
3. Merging results with intelligent NMS

This increases the effective resolution for small objects without
requiring prohibitively expensive full-resolution inference.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

from .yolo_detector import DetectionResult, YOLODetector

logger = logging.getLogger(__name__)


@dataclass
class SliceConfig:
    """Configuration for image slicing."""
    slice_height: int = 480
    slice_width: int = 480
    overlap_height_ratio: float = 0.2
    overlap_width_ratio: float = 0.2


class SAHIWrapper:
    """
    Wrapper for SAHI-style inference with YOLO detector.

    This implements a lightweight tiling approach without requiring
    the full SAHI dependency, keeping the solution minimal.
    """

    def __init__(
        self,
        detector: YOLODetector,
        slice_config: Optional[SliceConfig] = None,
    ):
        """
        Initialize SAHI wrapper.

        Args:
            detector: Base YOLO detector
            slice_config: Slicing configuration
        """
        self.detector = detector
        self.config = slice_config or SliceConfig()

    def detect(
        self,
        frame: np.ndarray,
    ) -> List[DetectionResult]:
        """
        Run detection with SAHI-style slicing.

        Args:
            frame: Input frame (BGR)

        Returns:
            List of DetectionResult
        """
        h, w = frame.shape[:2]
        slice_h = self.config.slice_height
        slice_w = self.config.slice_width

        # Adjust slice size if image is smaller
        slice_h = min(slice_h, h)
        slice_w = min(slice_w, w)

        overlap_h = int(slice_h * self.config.overlap_height_ratio)
        overlap_w = int(slice_w * self.config.overlap_width_ratio)

        all_detections = []

        # Calculate stride (step size)
        stride_h = slice_h - overlap_h
        stride_w = slice_w - overlap_w

        # Iterate over slices
        for y in range(0, h, stride_h):
            for x in range(0, w, stride_w):
                # Calculate slice boundaries with padding
                x1 = max(0, x - overlap_w // 2)
                y1 = max(0, y - overlap_h // 2)
                x2 = min(w, x + slice_w + overlap_w // 2)
                y2 = min(h, y + slice_h + overlap_h // 2)

                # Extract slice
                slice_img = frame[y1:y2, x1:x2]

                if slice_img.size == 0 or slice_img.shape[0] < 10 or slice_img.shape[1] < 10:
                    continue

                # Detect on slice
                try:
                    slice_detections = self.detector.detect(slice_img)

                    # Map coordinates back to original image
                    for det in slice_detections:
                        dx1, dy1, dx2, dy2 = det.bbox

                        # Clamp to slice boundaries
                        dx1 = max(0, min(dx1, x2 - x1))
                        dy1 = max(0, min(dy1, y2 - y1))
                        dx2 = max(dx1, min(dx2, x2 - x1))
                        dy2 = max(dy1, min(dy2, y2 - y1))

                        # Map to original coordinates
                        all_detections.append(DetectionResult(
                            bbox=(
                                int(dx1 + x1),
                                int(dy1 + y1),
                                int(dx2 + x1),
                                int(dy2 + y1),
                            ),
                            confidence=det.confidence,
                            class_id=det.class_id,
                            class_name=det.class_name,
                        ))
                except Exception as e:
                    logger.debug(f"Detection failed on slice: {e}")
                    continue

        # Merge detections with NMS
        merged = self._merge_detections(all_detections)

        return merged

    def _merge_detections(
        self,
        detections: List[DetectionResult],
    ) -> List[DetectionResult]:
        """
        Merge overlapping detections with weighted averaging.

        For overlapping boxes, we keep the one with higher confidence
        and use a slightly stricter IoU threshold to reduce duplicates.

        Args:
            detections: List of detections from all slices

        Returns:
            Merged detections
        """
        if not detections:
            return []

        # Convert to numpy arrays
        boxes = np.array([[d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]]
                         for d in detections])
        confidences = np.array([d.confidence for d in detections])

        # Use stricter NMS threshold for merging
        nms_threshold = self.detector.iou_threshold * 0.8

        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes.tolist(),
            scores=confidences.tolist(),
            score_threshold=self.detector.conf_threshold * 0.5,  # Lower threshold for NMS input
            nms_threshold=nms_threshold,
        )

        if len(indices) == 0:
            return []

        # Flatten indices
        if isinstance(indices, np.ndarray):
            indices = indices.flatten()
        else:
            indices = [i[0] for i in indices]

        return [detections[i] for i in indices]

    def visualize_slices(
        self,
        frame: np.ndarray,
        output_path: str,
    ) -> None:
        """
        Visualize the slicing strategy for debugging.

        Args:
            frame: Input frame
            output_path: Path to save visualization
        """
        import copy
        vis_frame = copy.deepcopy(frame)
        h, w = frame.shape[:2]

        slice_h = min(self.config.slice_height, h)
        slice_w = min(self.config.slice_width, w)
        overlap_h = int(slice_h * self.config.overlap_height_ratio)
        overlap_w = int(slice_w * self.config.overlap_width_ratio)

        stride_h = slice_h - overlap_h
        stride_w = slice_w - overlap_w

        # Draw slices
        for y in range(0, h, stride_h):
            for x in range(0, w, stride_w):
                x1 = max(0, x - overlap_w // 2)
                y1 = max(0, y - overlap_h // 2)
                x2 = min(w, x + slice_w + overlap_w // 2)
                y2 = min(h, y + slice_h + overlap_h // 2)

                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis_frame, f"slice", (x1 + 5, y1 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imwrite(output_path, vis_frame)
        logger.info(f"Slice visualization saved to {output_path}")
