"""
Configuration management for the drone tracking pipeline.
"""

import yaml
from pathlib import Path
from typing import Any, Dict
from dataclasses import dataclass, field


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    root_dir: str
    sequences_dir: str
    annotations_dir: str
    person_class_ids: list = field(default_factory=lambda: [1, 2])
    target_class_id: int = 0


@dataclass
class DetectionConfig:
    """Detection configuration."""
    model_name: str = "yolov8n.pt"
    input_size: tuple = field(default_factory=lambda: (960, 960))
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    use_sahi: bool = True
    slice_height: int = 480
    slice_width: int = 480
    overlap_ratio: float = 0.2
    small_object_threshold: int = 32
    use_p2: bool = True
    min_box_area: int = 0  # Minimum box area in pixels


@dataclass
class TrackingConfig:
    """Tracking configuration."""
    method: str = "bytetrack"
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    proximity_thresh: float = 0.5
    ap_thresh: float = 0.6
    std_weight_position: float = 0.1
    std_weight_velocity: float = 0.05
    min_track_length: int = 3
    max_age: int = 30


@dataclass
class CameraMotionConfig:
    """Camera motion compensation configuration."""
    enable_compensation: bool = True
    method: str = "optflow"
    flow_grid_size: int = 20
    flow_threshold: float = 2.0
    smoothing_window: int = 5
    use_global_motion: bool = True
    motion_inlier_threshold: float = 3.0


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    output_dir: str = "outputs"
    show_fps: bool = True
    show_confidence: bool = True
    trajectory_length: int = 20
    box_color: tuple = field(default_factory=lambda: (0, 255, 0))
    text_color: tuple = field(default_factory=lambda: (255, 255, 255))
    trajectory_color: tuple = field(default_factory=lambda: (255, 0, 0))
    box_thickness: int = 2
    text_thickness: int = 1


@dataclass
class EdgeOptimizationConfig:
    """Edge deployment configuration."""
    target_device: str = "jetson"
    use_fp16: bool = False
    use_tensorrt: bool = False
    batch_size: int = 1
    max_memory_mb: int = 4000


@dataclass
class InferenceConfig:
    """Inference configuration."""
    sequence: str = "uav0000117_02622_v"
    start_frame: int = 0
    end_frame: int = -1
    output_video_name: str = "tracking_output.mp4"
    output_fps: int = 30


@dataclass
class BenchmarkConfig:
    """Benchmark configuration."""
    enable: bool = True
    warmup_frames: int = 10
    print_per_frame_stats: bool = False


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    save_to_file: bool = True
    log_dir: str = "outputs/logs"


@dataclass
class Config:
    """Main configuration class."""
    dataset: DatasetConfig
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    camera_motion: CameraMotionConfig = field(default_factory=CameraMotionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    edge_optimization: EdgeOptimizationConfig = field(default_factory=EdgeOptimizationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def load_config(config_path: str = "configs/config.yaml") -> Config:
    """Load configuration from YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    # Create nested config objects
    dataset_config = DatasetConfig(**config_dict.get("dataset", {}))
    detection_config = DetectionConfig(**config_dict.get("detection", {}))
    tracking_config = TrackingConfig(**config_dict.get("tracking", {}))
    camera_motion_config = CameraMotionConfig(**config_dict.get("camera_motion", {}))
    visualization_config = VisualizationConfig(**config_dict.get("visualization", {}))
    edge_config = EdgeOptimizationConfig(**config_dict.get("edge_optimization", {}))
    inference_config = InferenceConfig(**config_dict.get("inference", {}))
    benchmark_config = BenchmarkConfig(**config_dict.get("benchmark", {}))
    logging_config = LoggingConfig(**config_dict.get("logging", {}))

    return Config(
        dataset=dataset_config,
        detection=detection_config,
        tracking=tracking_config,
        camera_motion=camera_motion_config,
        visualization=visualization_config,
        edge_optimization=edge_config,
        inference=inference_config,
        benchmark=benchmark_config,
        logging=logging_config,
    )
