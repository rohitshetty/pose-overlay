"""Deadlift form analyzer - detects hip shooting."""

from dataclasses import dataclass

from pose_analyzer.models import FrameData, AnalysisEvent
from pose_analyzer.analyzers.base import BaseAnalyzer


# Detection thresholds
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02  # Min difference between hip and shoulder velocity
HIP_SHOOT_MIN_VELOCITY = 0.01  # Min hip velocity to consider


@dataclass
class HipShootEvent(AnalysisEvent):
    """Detected hip shooting event."""
    hip_velocity: float
    shoulder_velocity: float
    difference: float


class DeadliftAnalyzer(BaseAnalyzer):
    """
    Analyzes deadlift form for hip shooting.

    Hip shooting occurs when hips rise significantly faster than shoulders,
    indicating a form breakdown where the lifter's back angle becomes
    more horizontal during the pull.
    """

    def __init__(
        self,
        velocity_threshold: float = HIP_SHOOT_VELOCITY_THRESHOLD,
        min_velocity: float = HIP_SHOOT_MIN_VELOCITY
    ):
        """
        Initialize the analyzer.

        Args:
            velocity_threshold: Minimum velocity difference to flag as hip shoot
            min_velocity: Minimum hip velocity to consider (filters noise)
        """
        self.velocity_threshold = velocity_threshold
        self.min_velocity = min_velocity

    @property
    def name(self) -> str:
        return "Deadlift Hip Shoot Detector"

    def analyze(self, frame_data: list[FrameData]) -> list[HipShootEvent]:
        """
        Analyze frame data to detect hip shooting events.

        Args:
            frame_data: List of FrameData from video processing

        Returns:
            List of HipShootEvent instances where hip shooting was detected
        """
        events: list[HipShootEvent] = []

        for i in range(1, len(frame_data)):
            prev = frame_data[i - 1]
            curr = frame_data[i]

            # Calculate velocity from position change
            hip_velocity = prev.hip_y - curr.hip_y
            shoulder_velocity = prev.shoulder_y - curr.shoulder_y

            # Detect hip shooting: hips rising faster than shoulders
            velocity_difference = hip_velocity - shoulder_velocity
            is_hip_rising = hip_velocity > self.min_velocity
            is_significant_difference = velocity_difference > self.velocity_threshold

            if is_hip_rising and is_significant_difference:
                events.append(HipShootEvent(
                    frame=curr.frame,
                    message=f"Hip shooting detected: hips rising {velocity_difference:.4f} faster than shoulders",
                    hip_velocity=hip_velocity,
                    shoulder_velocity=shoulder_velocity,
                    difference=velocity_difference
                ))

        return events

    def print_report(self, events: list[HipShootEvent]) -> None:
        """Print hip shoot analysis report."""
        print("\n--- Hip Shoot Analysis ---")

        if events:
            print(f"Detected {len(events)} potential hip-shooting frames:")
            for event in events[:10]:
                print(
                    f"  Frame {event.frame}: "
                    f"hip velocity {event.hip_velocity:.4f} "
                    f"vs shoulder {event.shoulder_velocity:.4f}"
                )
            if len(events) > 10:
                print(f"  ... and {len(events) - 10} more")
        else:
            print("No significant hip shooting detected!")
