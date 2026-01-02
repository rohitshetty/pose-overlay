"""Shared data models for pose analysis."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FrameData:
    """Position and velocity data for a single frame."""
    frame: int
    hip_x: float
    hip_y: float
    shoulder_x: float
    shoulder_y: float
    hip_velocity: float
    shoulder_velocity: float

    @property
    def hip_shoulder_ratio(self) -> float:
        """Ratio of hip Y to shoulder Y position."""
        return self.hip_y / self.shoulder_y if self.shoulder_y > 0 else 0


@dataclass
class AnalysisEvent:
    """Base class for analysis events detected by analyzers."""
    frame: int
    message: str
