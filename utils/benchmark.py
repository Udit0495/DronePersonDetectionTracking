"""
Benchmarking utilities for performance measurement.
"""

import time
import psutil
import platform
from typing import Dict, Optional
from dataclasses import dataclass, field
from collections import deque


@dataclass
class TimingStats:
    """Timing statistics for a pipeline stage."""
    total_time: float = 0.0
    count: int = 0
    min_time: float = float("inf")
    max_time: float = 0.0

    @property
    def avg_time(self) -> float:
        return self.total_time / self.count if self.count > 0 else 0.0

    @property
    def fps(self) -> float:
        return 1.0 / self.avg_time if self.avg_time > 0 else 0.0


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    preprocessing: TimingStats = field(default_factory=TimingStats)
    detection: TimingStats = field(default_factory=TimingStats)
    tracking: TimingStats = field(default_factory=TimingStats)
    camera_motion: TimingStats = field(default_factory=TimingStats)
    total: TimingStats = field(default_factory=TimingStats)

    # System info
    cpu_usage: float = 0.0
    memory_usage_mb: float = 0.0
    gpu_memory_mb: float = 0.0

    # Frame history for FPS calculation
    frame_times: deque = field(default_factory=lambda: deque(maxlen=30))

    def print_summary(self) -> None:
        """Print benchmark summary."""
        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)

        stages = [
            ("Preprocessing", self.preprocessing),
            ("Detection", self.detection),
            ("Camera Motion", self.camera_motion),
            ("Tracking", self.tracking),
            ("TOTAL", self.total),
        ]

        for name, stats in stages:
            if stats.count > 0:
                print(f"\n{name}:")
                print(f"  Time: {stats.avg_time*1000:.2f} ms avg | "
                      f"{stats.min_time*1000:.2f} ms min | "
                      f"{stats.max_time*1000:.2f} ms max")
                print(f"  FPS: {stats.fps:.2f}")

        print(f"\nSystem Resources:")
        print(f"  CPU Usage: {self.cpu_usage:.1f}%")
        print(f"  Memory Usage: {self.memory_usage_mb:.1f} MB")
        if self.gpu_memory_mb > 0:
            print(f"  GPU Memory: {self.gpu_memory_mb:.1f} MB")
        print("=" * 60 + "\n")


class Benchmark:
    """Benchmark context manager for measuring pipeline performance."""

    def __init__(self, warmup_frames: int = 10):
        """
        Initialize benchmark.

        Args:
            warmup_frames: Number of warmup frames before recording
        """
        self.warmup_frames = warmup_frames
        self.frame_count = 0
        self.results = BenchmarkResults()

        # Stage timing
        self._stage_start: Optional[float] = None
        self._current_stage: Optional[str] = None

    def is_warmup(self) -> bool:
        """Check if currently in warmup phase."""
        return self.frame_count < self.warmup_frames

    def start_frame(self) -> None:
        """Start timing a new frame."""
        if not self.is_warmup():
            self._frame_start = time.time()

    def end_frame(self) -> None:
        """End timing for current frame."""
        if not self.is_warmup() and hasattr(self, "_frame_start"):
            frame_time = time.time() - self._frame_start
            self.results.frame_times.append(frame_time)

            # Update total stats
            self.results.total.count += 1
            self.results.total.total_time += frame_time
            self.results.total.min_time = min(self.results.total.min_time, frame_time)
            self.results.total.max_time = max(self.results.total.max_time, frame_time)

        self.frame_count += 1

    def start_stage(self, stage: str) -> None:
        """Start timing a pipeline stage."""
        if not self.is_warmup():
            self._current_stage = stage
            self._stage_start = time.time()

    def end_stage(self, stage: str) -> None:
        """End timing for a pipeline stage."""
        if not self.is_warmup() and self._stage_start is not None:
            elapsed = time.time() - self._stage_start
            stats = getattr(self.results, stage, None)
            if stats is not None:
                stats.count += 1
                stats.total_time += elapsed
                stats.min_time = min(stats.min_time, elapsed)
                stats.max_time = max(stats.max_time, elapsed)
            self._stage_start = None
            self._current_stage = None

    def update_system_info(self) -> None:
        """Update system resource usage."""
        self.results.cpu_usage = psutil.cpu_percent()
        self.results.memory_usage_mb = psutil.virtual_memory().used / (1024 * 1024)

        # Try to get GPU info
        try:
            import torch
            if torch.cuda.is_available():
                self.results.gpu_memory_mb = (
                    torch.cuda.memory_allocated() / (1024 * 1024)
                )
        except ImportError:
            pass


def get_hardware_info() -> Dict[str, str]:
    """Get hardware information for logging."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }

    # CPU info
    info["cpu_count"] = str(psutil.cpu_count())

    # Memory info
    mem = psutil.virtual_memory()
    info["total_memory_gb"] = f"{mem.total / (1024**3):.1f}"

    # GPU info
    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = str(torch.cuda.device_count())
    except ImportError:
        info["pytorch_version"] = "Not installed"

    return info
