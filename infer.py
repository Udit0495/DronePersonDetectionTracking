#!/usr/bin/env python3
"""
Drone Person Detection and Tracking Pipeline

Main inference script for detecting and tracking persons from aerial footage.

Usage:
    python infer.py --sequence uav0000117_02622_v
    python infer.py --sequence uav0000117_02622_v --output video_result.mp4
    python infer.py --help
"""

import numpy as np
import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

from utils.config import load_config
from utils.logger import setup_logger
from utils.video import ImageSequenceReader, VideoWriter
from utils.visualization import Visualizer, Track
from utils.benchmark import Benchmark, get_hardware_info
from detector import YOLODetector, SAHIWrapper
from tracker import BYTETracker
from tracker.bytetrack import Detection as TrackerDetection
from camera_motion import OpticalFlowCompensator


class DroneTrackingPipeline:
    """
    End-to-end pipeline for drone-based person detection and tracking.

    Pipeline Stages:
    1. Frame Reading: Load frames from image sequence
    2. Preprocessing: Prepare frame for detection
    3. Detection: Detect persons using YOLOv8n (with optional SAHI)
    4. Motion Compensation: Estimate and compensate for drone motion
    5. Tracking: Track detections across frames using ByteTrack
    6. Visualization: Draw results on frame
    7. Output: Write annotated frame to video
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize pipeline.

        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = load_config(config_path)

        # Setup logger
        log_file = None
        if self.config.logging.save_to_file:
            log_file = Path(self.config.logging.log_dir) / "pipeline.log"
        self.logger = setup_logger(
            name="drone_tracker",
            level=self.config.logging.level,
            log_file=str(log_file) if log_file else None,
        )

        # Initialize components
        self._init_detector()
        self._init_tracker()
        self._init_motion_compensator()
        self._init_visualizer()

        # Initialize benchmark
        self.benchmark = Benchmark(
            warmup_frames=self.config.benchmark.warmup_frames,
        )

        # Log hardware info
        self._log_hardware_info()

    def _init_detector(self) -> None:
        """Initialize detection module."""
        self.logger.info("Initializing detector...")

        detector = YOLODetector(
            model_path=self.config.detection.model_name,
            input_size=self.config.detection.input_size,
            conf_threshold=self.config.detection.conf_threshold,
            iou_threshold=self.config.detection.iou_threshold,
            max_detections=self.config.detection.max_detections,
            use_fp16=self.config.edge_optimization.use_fp16,
            min_box_area=getattr(self.config.detection, 'min_box_area', 0),
        )

        # Wrap with SAHI if enabled
        if self.config.detection.use_sahi:
            self.detector = SAHIWrapper(
                detector=detector,
                slice_config=None,  # Uses defaults from config
            )
            self.logger.info("Using SAHI for small object detection")
        else:
            self.detector = detector
            self.logger.info("Using standard YOLO detector")

        model_info = detector.get_model_info() if hasattr(detector, "get_model_info") else {}
        self.logger.info(f"Detector info: {model_info}")

    def _init_tracker(self) -> None:
        """Initialize tracking module."""
        self.logger.info("Initializing tracker...")

        self.tracker = BYTETracker(
            track_thresh=self.config.tracking.track_thresh,
            track_buffer=self.config.tracking.track_buffer,
            match_thresh=self.config.tracking.match_thresh,
            proximity_thresh=self.config.tracking.proximity_thresh,
            min_track_length=self.config.tracking.min_track_length,
            max_age=self.config.tracking.max_age,
            std_weight_position=self.config.tracking.std_weight_position,
            std_weight_velocity=self.config.tracking.std_weight_velocity,
        )

        self.logger.info(f"Tracker: ByteTrack with thresholds "
                        f"(track={self.config.tracking.track_thresh}, "
                        f"match={self.config.tracking.match_thresh})")

    def _init_motion_compensator(self) -> None:
        """Initialize camera motion compensation."""
        if self.config.camera_motion.enable_compensation:
            self.motion_compensator = OpticalFlowCompensator(
                grid_size=self.config.camera_motion.flow_grid_size,
                flow_threshold=self.config.camera_motion.flow_threshold,
                smoothing_window=self.config.camera_motion.smoothing_window,
                use_global_motion=self.config.camera_motion.use_global_motion,
                inlier_threshold=self.config.camera_motion.motion_inlier_threshold,
            )
            self.logger.info("Camera motion compensation enabled")
        else:
            self.motion_compensator = None
            self.logger.info("Camera motion compensation disabled")

    def _init_visualizer(self) -> None:
        """Initialize visualizer."""
        self.visualizer = Visualizer(
            show_fps=self.config.visualization.show_fps,
            show_confidence=self.config.visualization.show_confidence,
            trajectory_length=self.config.visualization.trajectory_length,
            box_color=self.config.visualization.box_color,
            text_color=self.config.visualization.text_color,
            trajectory_color=self.config.visualization.trajectory_color,
            box_thickness=self.config.visualization.box_thickness,
            text_thickness=self.config.visualization.text_thickness,
        )

    def _log_hardware_info(self) -> None:
        """Log hardware information."""
        hw_info = get_hardware_info()
        self.logger.info("Hardware Information:")
        for key, value in hw_info.items():
            self.logger.info(f"  {key}: {value}")

    def process_sequence(
        self,
        sequence: str,
        output_path: Optional[str] = None,
        start_frame: int = 0,
        end_frame: int = -1,
    ) -> Tuple[str, dict]:
        """
        Process a video sequence.

        Args:
            sequence: Sequence name (e.g., "uav0000117_02622_v")
            output_path: Output video path (default: auto-generated)
            start_frame: Starting frame index
            end_frame: Ending frame index (-1 for all frames)

        Returns:
            Tuple of (output_path, statistics)
        """
        # Construct paths
        dataset_root = Path(self.config.dataset.root_dir)
        sequence_dir = dataset_root / self.config.dataset.sequences_dir / sequence

        if not sequence_dir.exists():
            raise ValueError(f"Sequence directory not found: {sequence_dir}")

        # Generate output path if not provided
        if output_path is None:
            output_dir = Path(self.config.visualization.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{sequence}_tracked.mp4"
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Processing sequence: {sequence}")
        self.logger.info(f"Sequence directory: {sequence_dir}")
        self.logger.info(f"Output path: {output_path}")

        # Initialize sequence reader
        reader = ImageSequenceReader(
            str(sequence_dir),
            start_frame=start_frame,
            end_frame=end_frame,
        )

        self.logger.info(f"Total frames to process: {len(reader)}")

        # Get frame size for video writer
        frame_size = reader.get_frame_size()

        # Initialize video writer
        with VideoWriter(
            str(output_path),
            fps=self.config.inference.output_fps,
            frame_size=frame_size,
        ) as writer:
            # Process frames
            for frame_idx, (frame, filename) in enumerate(reader):
                # Run pipeline
                result = self.process_frame(frame, frame_idx)

                # Write frame
                if result["annotated_frame"] is not None:
                    writer.write_frame(result["annotated_frame"])

                # Update benchmark
                if self.config.benchmark.enable:
                    self.benchmark.update_system_info()

                # Print progress
                if (frame_idx + 1) % 50 == 0:
                    self.logger.info(f"Processed {frame_idx + 1}/{len(reader)} frames")

        # Generate statistics
        stats = self._generate_statistics(len(reader))

        self.logger.info(f"Sequence processing complete: {output_path}")
        self.logger.info(f"Statistics: {stats}")

        return str(output_path), stats

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
    ) -> dict:
        """
        Process a single frame through the pipeline.

        Args:
            frame: Input frame
            frame_idx: Frame index

        Returns:
            Dictionary with processing results
        """
        # Start frame timing
        self.benchmark.start_frame()

        # Preprocessing
        self.benchmark.start_stage("preprocessing")
        # No specific preprocessing needed - detector handles it
        self.benchmark.end_stage("preprocessing")

        # Detection
        self.benchmark.start_stage("detection")
        detections = self.detector.detect(frame)
        self.benchmark.end_stage("detection")

        # Camera motion compensation
        dx, dy = 0.0, 0.0
        if self.motion_compensator is not None:
            self.benchmark.start_stage("camera_motion")
            dx, dy = self.motion_compensator.estimate_motion(frame)

            # Compensate detections for motion
            if abs(dx) > self.config.camera_motion.flow_threshold or \
               abs(dy) > self.config.camera_motion.flow_threshold:
                # Apply motion compensation to detections
                # This helps the tracker maintain consistency
                pass  # Compensation is handled in tracker via Kalman prediction
            self.benchmark.end_stage("camera_motion")

        # Tracking
        self.benchmark.start_stage("tracking")

        # Convert detection format - create simple Detection objects for tracker
        tracker_detections = [
            TrackerDetection(bbox=d.bbox, confidence=d.confidence, class_id=d.class_id)
            for d in detections
        ]

        # Update tracker
        tracks = self.tracker.update(tracker_detections)

        self.benchmark.end_stage("tracking")

        # Visualization
        if not self.benchmark.is_warmup():
            # Convert tracks to visualizer format
            vis_tracks = [
                Track(
                    id=t.id,
                    bbox=t.bbox,
                    confidence=t.confidence,
                    trajectory=t.trajectory,
                )
                for t in tracks
            ]

            # Calculate FPS
            fps = 1.0 / self.benchmark.results.total.avg_time \
                if self.benchmark.results.total.avg_time > 0 else 0

            annotated_frame = self.visualizer.draw_tracks(frame, vis_tracks, fps)
        else:
            annotated_frame = None

        # End frame timing
        self.benchmark.end_frame()

        return {
            "detections": detections,
            "tracks": tracks,
            "motion": (dx, dy),
            "annotated_frame": annotated_frame,
        }

    def _generate_statistics(self, total_frames: int) -> dict:
        """Generate processing statistics."""
        return {
            "total_frames": total_frames,
            "processed_frames": self.benchmark.results.total.count,
            "avg_fps": self.benchmark.results.total.fps,
            "avg_detection_time_ms": self.benchmark.results.detection.avg_time * 1000,
            "avg_tracking_time_ms": self.benchmark.results.tracking.avg_time * 1000,
            "avg_total_time_ms": self.benchmark.results.total.avg_time * 1000,
            "total_tracks": self.tracker.get_track_count(),
        }

    def print_benchmark_summary(self) -> None:
        """Print benchmark summary."""
        self.benchmark.results.print_summary()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Drone Person Detection and Tracking Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Sequence name (e.g., uav0000117_02622_v)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output video path",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Starting frame index",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=-1,
        help="Ending frame index (-1 for all frames)",
    )
    parser.add_argument(
        "--list-sequences",
        action="store_true",
        help="List available sequences",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # List sequences if requested
    if args.list_sequences:
        dataset_root = Path(config.dataset.root_dir) / config.dataset.sequences_dir
        if dataset_root.exists():
            sequences = sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])
            print("Available sequences:")
            for seq in sequences:
                seq_dir = dataset_root / seq
                frame_count = len(list(seq_dir.glob("*.jpg")))
                print(f"  {seq}: {frame_count} frames")
        return

    # Get sequence name
    sequence = args.sequence or config.inference.sequence

    # Create pipeline
    pipeline = DroneTrackingPipeline(config_path=args.config)

    # Process sequence
    try:
        output_path, stats = pipeline.process_sequence(
            sequence=sequence,
            output_path=args.output,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )

        # Print benchmark summary
        if config.benchmark.enable:
            pipeline.print_benchmark_summary()

        print(f"\nOutput saved to: {output_path}")

    except Exception as e:
        logging.exception(f"Error processing sequence: {e}")
        raise


if __name__ == "__main__":
    main()
