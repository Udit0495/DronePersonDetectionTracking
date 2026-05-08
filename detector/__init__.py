"""
Detection module for drone-based person detection.
"""

from .yolo_detector import YOLODetector
from .sahi_wrapper import SAHIWrapper

__all__ = ["YOLODetector", "SAHIWrapper"]
