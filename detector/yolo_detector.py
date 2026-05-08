"""
YOLO-based detector optimized for small object detection in aerial footage.

Architecture Choice: YOLOv8n (Nano)
------------------------------------
Why YOLOv8n for drone person detection:
1. Lightweight: ~6MB model size, suitable for edge deployment
2. Fast: 30-80+ FPS on CPU, 150+ FPS on GPU
3. Anchor-free: Better handles varying aspect ratios of aerial persons
4. P2 segment: The small-object detection head processes 80x80 feature maps,
   crucial for detecting tiny persons (<32 pixels)
5. Modern architecture: CSP bottlenecks, PANet neck, and improved loss functions

Modifications for Drone Scenarios:
---------------------------------
1. Higher input resolution (960x960) for better small object detection
2. Lower confidence threshold (0.25) to catch distant persons
3. SAHI tiling for detecting objects smaller than the network's receptive field
4. Fine-tuned NMS IoU threshold (0.45) to reduce false positives in dense scenes
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int = 0
    class_name: str = "person"


class YOLODetector:
    """
    YOLOv8 detector optimized for small object detection in aerial footage.

    Key optimizations:
    - Higher input resolution for small objects
    - Optimized confidence/IoU thresholds
    - Optional SAHI integration
    - CPU/GPU agnostic
    """

    # VisDrone class names (when using VisDrone-trained models)
    VISDRONE_CLASS_NAMES = {
        0: "pedestrian",   # Individual person
        1: "people",       # Group of people
        2: "bicycle",
        3: "car",
        4: "van",
        5: "truck",
        6: "tricycle",
        7: "awning-tricycle",
        8: "bus",
        9: "motor",
    }

    # Classes to detect as persons (both individual and groups)
    PERSON_CLASS_IDS = [0, 1]  # pedestrian and people

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        input_size: Tuple[int, int] = (960, 960),
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 300,
        device: Optional[str] = None,
        use_fp16: bool = False,
        min_box_area: int = 0,  # Minimum box area to filter small detections
    ):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to pretrained weights or model name
            input_size: Input size (width, height)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            device: Device to run on ('cpu', 'cuda', or None for auto)
            use_fp16: Whether to use FP16 precision
        """
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.use_fp16 = use_fp16
        self.min_box_area = min_box_area

        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing YOLO detector on device: {self.device}")

        # Load model
        self._load_model(model_path)

        # Detect model type (COCO vs VisDrone) based on number of classes
        self._detect_model_type()

        # Warmup
        self._warmup()

    def _load_model(self, model_path: str) -> None:
        """Load YOLO model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model.to(self.device)

            # Set model parameters
            self.model.conf = self.conf_threshold
            self.model.iou = self.iou_threshold

            # Get model size for logging
            if Path(model_path).exists():
                model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)
            else:
                model_size_mb = 0  # Will be downloaded

            logger.info(f"YOLO model loaded. Size: {model_size_mb:.1f}MB")

        except ImportError:
            raise ImportError(
                "ultralytics package not found. Install with: pip install ultralytics"
            )

    def _detect_model_type(self) -> None:
        """Detect if model is COCO or VisDrone trained based on class count."""
        if hasattr(self.model, 'names') and self.model.names:
            num_classes = len(self.model.names)
            # VisDrone has 10 classes, COCO has 80
            self.is_visdrone_model = (num_classes == 10)
        else:
            # Default to COCO for backwards compatibility
            self.is_visdrone_model = False

        # Set person class IDs based on model type
        if self.is_visdrone_model:
            self.person_class_ids = self.PERSON_CLASS_IDS  # [0, 1]
            logger.info("Using VisDrone model - detecting classes 0 (pedestrian) and 1 (people)")
        else:
            self.person_class_ids = [0]  # COCO person class
            logger.info("Using COCO model - detecting class 0 (person)")

    def _warmup(self) -> None:
        """Warmup model with dummy input."""
        # Create a dummy image in the correct format (BGR numpy array)
        dummy_input = np.random.randint(
            0, 255,
            (self.input_size[1], self.input_size[0], 3),
            dtype=np.uint8
        )
        _ = self.model.predict(
            dummy_input,
            verbose=False,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
        )

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for inference.

        Args:
            frame: Input frame (BGR)

        Returns:
            Preprocessed frame
        """
        # YOLO handles preprocessing internally, but we can resize here
        # to control input size
        if frame.shape[:2][::-1] != self.input_size:
            # Use letterbox to maintain aspect ratio
            return self._letterbox_resize(frame, self.input_size)
        return frame

    def _letterbox_resize(
        self,
        img: np.ndarray,
        target_size: Tuple[int, int],
        color: Tuple[int, int, int] = (114, 114, 114),
    ) -> np.ndarray:
        """
        Letterbox resize while maintaining aspect ratio.

        Args:
            img: Input image
            target_size: Target size (width, height)
            color: Padding color

        Returns:
            Resized and padded image
        """
        target_w, target_h = target_size
        h, w = img.shape[:2]

        # Calculate scale
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad
        padded = np.full((target_h, target_w, 3), color, dtype=np.uint8)
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

        return padded

    def detect(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
    ) -> List[DetectionResult]:
        """
        Run detection on frame.

        Args:
            frame: Input frame (BGR)
            frame_idx: Frame index for logging

        Returns:
            List of DetectionResult
        """
        # Run inference
        results = self.model.predict(
            frame,
            imgsz=self.input_size[0],
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            verbose=False,
            device=self.device,
            half=self.use_fp16,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())

                    # Filter for person classes based on model type
                    if cls in self.person_class_ids:
                        # Calculate box area
                        box_area = (x2 - x1) * (y2 - y1)

                        # Filter by minimum box area
                        if box_area >= self.min_box_area:
                            # Map both VisDrone classes to person for consistency
                            detections.append(DetectionResult(
                                bbox=(int(x1), int(y1), int(x2), int(y2)),
                                confidence=conf,
                                class_id=cls,
                                class_name="person",
                            ))

        return detections

    def detect_with_tiling(
        self,
        frame: np.ndarray,
        slice_size: Tuple[int, int] = (480, 480),
        overlap_ratio: float = 0.2,
    ) -> List[DetectionResult]:
        """
        Run detection with SAHI-style tiling for small objects.

        Tiling Strategy:
        - Divide image into overlapping tiles
        - Detect on each tile independently
        - Merge results with NMS
        - Helps detect objects smaller than the network's effective receptive field

        Args:
            frame: Input frame
            slice_size: Size of each tile (width, height)
            overlap_ratio: Overlap between tiles (0-1)

        Returns:
            List of DetectionResult
        """
        h, w = frame.shape[:2]
        slice_w, slice_h = slice_size
        overlap_w = int(slice_w * overlap_ratio)
        overlap_h = int(slice_h * overlap_ratio)

        all_detections = []
        frame_id = 0

        # Generate tiles
        for y in range(0, h, slice_h - overlap_h):
            for x in range(0, w, slice_w - overlap_w):
                # Extract tile with padding
                x1 = max(0, x - overlap_w // 2)
                y1 = max(0, y - overlap_h // 2)
                x2 = min(w, x + slice_w + overlap_w // 2)
                y2 = min(h, y + slice_h + overlap_h // 2)

                tile = frame[y1:y2, x1:x2]

                if tile.size == 0:
                    continue

                # Detect on tile
                tile_detections = self.detect(tile, frame_id)

                # Map coordinates back to original frame
                for det in tile_detections:
                    dx1, dy1, dx2, dy2 = det.bbox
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

                frame_id += 1

        # Merge overlapping detections
        merged = self._merge_detections(all_detections)

        return merged

    def _merge_detections(
        self,
        detections: List[DetectionResult],
    ) -> List[DetectionResult]:
        """
        Merge overlapping detections using NMS.

        Args:
            detections: List of detections

        Returns:
            Merged detections
        """
        if not detections:
            return []

        # Convert to numpy array
        boxes = np.array([d.bbox for d in detections])
        confidences = np.array([d.confidence for d in detections])

        # OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes.tolist(),
            scores=confidences.tolist(),
            score_threshold=self.conf_threshold,
            nms_threshold=self.iou_threshold,
        )

        if len(indices) == 0:
            return []

        # Flatten indices
        if isinstance(indices, np.ndarray):
            indices = indices.flatten()
        else:
            indices = [i[0] for i in indices]

        return [detections[i] for i in indices]

    def get_model_info(self) -> Dict[str, any]:
        """Get model information."""
        return {
            "model_name": "YOLOv8n",
            "input_size": self.input_size,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "device": self.device,
            "fp16": self.use_fp16,
        }
