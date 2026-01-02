"""Lift/event detection based on motion patterns."""

from dataclasses import dataclass
from typing import Optional

from pose_analyzer.models import FrameData


@dataclass
class LiftEvent:
    """Detected lift event with frame boundaries."""
    start_frame: int
    end_frame: int
    peak_velocity_frame: int
    duration_frames: int


class LiftDetector:
    """
    Detects lift events using stillness → velocity pattern.

    A lift is detected when:
    1. Near-zero velocity for a stillness period (bracing)
    2. Followed by sustained upward velocity (the pull)
    """

    def __init__(
        self,
        fps: int = 30,
        stillness_threshold: float = 0.005,
        stillness_duration: float = 0.5,
        velocity_threshold: float = 0.015,
        velocity_duration: float = 0.8,
        buffer_before: float = 1.5,
        buffer_after: float = 2.0,
    ):
        """
        Initialize detector.

        Args:
            fps: Video frames per second (for duration calculations)
            stillness_threshold: Max velocity magnitude to count as "still"
            stillness_duration: Required stillness duration in seconds
            velocity_threshold: Min velocity to count as "moving up"
            velocity_duration: Required sustained velocity duration in seconds
            buffer_before: Seconds to include before detected lift start
            buffer_after: Seconds to include after detected lift end
        """
        self.fps = fps
        self.stillness_threshold = stillness_threshold
        self.stillness_frames = int(stillness_duration * fps)
        self.velocity_threshold = velocity_threshold
        self.velocity_frames = int(velocity_duration * fps)
        self.buffer_before = int(buffer_before * fps)
        self.buffer_after = int(buffer_after * fps)

    def detect(self, frame_data: list[FrameData]) -> list[LiftEvent]:
        """
        Detect lift events in frame data.

        Args:
            frame_data: List of FrameData from video processing

        Returns:
            List of LiftEvent instances
        """
        if len(frame_data) < self.stillness_frames + self.velocity_frames:
            return []

        events = []
        i = 0

        while i < len(frame_data) - self.velocity_frames:
            # Look for stillness period
            stillness_start = self._find_stillness(frame_data, i)
            if stillness_start is None:
                i += 1
                continue

            # Look for velocity spike after stillness
            velocity_start = stillness_start + self.stillness_frames
            if velocity_start >= len(frame_data):
                break

            velocity_result = self._find_velocity_spike(frame_data, velocity_start)
            if velocity_result is None:
                i = stillness_start + 1
                continue

            velocity_end, peak_frame = velocity_result

            # Found a lift event
            events.append(LiftEvent(
                start_frame=frame_data[stillness_start].frame,
                end_frame=frame_data[min(velocity_end, len(frame_data) - 1)].frame,
                peak_velocity_frame=frame_data[peak_frame].frame,
                duration_frames=velocity_end - stillness_start
            ))

            # Skip past this event
            i = velocity_end + 1

        return events

    def _find_stillness(self, frame_data: list[FrameData], start_idx: int) -> Optional[int]:
        """Find a stillness period starting at or after start_idx."""
        for i in range(start_idx, len(frame_data) - self.stillness_frames):
            if self._is_still_period(frame_data, i):
                return i
        return None

    def _is_still_period(self, frame_data: list[FrameData], start_idx: int) -> bool:
        """Check if frames starting at start_idx represent stillness."""
        for j in range(self.stillness_frames):
            idx = start_idx + j
            if idx >= len(frame_data):
                return False
            fd = frame_data[idx]
            combined_velocity = abs(fd.hip_velocity) + abs(fd.shoulder_velocity)
            if combined_velocity > self.stillness_threshold:
                return False
        return True

    def _find_velocity_spike(
        self,
        frame_data: list[FrameData],
        start_idx: int
    ) -> Optional[tuple[int, int]]:
        """
        Find sustained upward velocity starting near start_idx.

        Returns:
            Tuple of (end_index, peak_velocity_index) or None
        """
        # Allow small gap after stillness for the pull to start
        search_window = min(self.fps // 2, 15)  # 0.5 sec or 15 frames

        for offset in range(search_window):
            check_idx = start_idx + offset
            if check_idx + self.velocity_frames >= len(frame_data):
                return None

            result = self._check_velocity_period(frame_data, check_idx)
            if result is not None:
                return result

        return None

    def _check_velocity_period(
        self,
        frame_data: list[FrameData],
        start_idx: int
    ) -> Optional[tuple[int, int]]:
        """Check if there's sustained upward velocity from start_idx."""
        upward_count = 0
        peak_velocity = 0
        peak_idx = start_idx
        end_idx = start_idx

        for j in range(self.velocity_frames * 2):  # Look for up to 2x duration
            idx = start_idx + j
            if idx >= len(frame_data):
                break

            fd = frame_data[idx]
            # Both hips and shoulders should be moving up (positive velocity)
            if fd.hip_velocity > self.velocity_threshold and fd.shoulder_velocity > 0:
                upward_count += 1
                end_idx = idx
                if fd.hip_velocity > peak_velocity:
                    peak_velocity = fd.hip_velocity
                    peak_idx = idx
            elif upward_count > 0 and fd.hip_velocity < 0:
                # Velocity reversed (lift complete or descent)
                break

        if upward_count >= self.velocity_frames:
            return (end_idx, peak_idx)
        return None

    def get_trim_bounds(
        self,
        events: list[LiftEvent],
        total_frames: int
    ) -> Optional[tuple[int, int]]:
        """
        Get frame bounds for trimming video to include all detected lifts.

        Args:
            events: List of detected LiftEvent
            total_frames: Total frames in video

        Returns:
            Tuple of (start_frame, end_frame) or None if no events
        """
        if not events:
            return None

        # Get bounds that include all events with buffer
        start = max(1, events[0].start_frame - self.buffer_before)
        end = min(total_frames, events[-1].end_frame + self.buffer_after)

        return (start, end)
