"""Lift/event detection based on motion patterns."""

from dataclasses import dataclass
from typing import Optional

from pose_analyzer.models import FrameData


@dataclass
class LiftEvent:
    """Detected lift event with frame boundaries."""
    start_frame: int
    end_frame: int
    hip_start_y: float
    hip_end_y: float
    duration_frames: int


class LiftDetector:
    """
    Detects lift events by tracking hip position changes.

    A lift is detected when:
    1. Hip is in a low position (bent over, high Y value)
    2. Hip rises significantly (Y decreases) over a short period
    3. Hip reaches a high position (standing, low Y value)
    """

    def __init__(
        self,
        fps: int = 30,
        bent_threshold: float = 0.45,
        standing_threshold: float = 0.20,
        min_rise: float = 0.20,
        rise_window_sec: float = 3.0,
        buffer_before: float = 1.0,
        buffer_after: float = 2.0,
    ):
        """
        Initialize detector.

        Args:
            fps: Video frames per second
            bent_threshold: Hip Y above this = bent over position
            standing_threshold: Hip Y below this = standing/lockout
            min_rise: Minimum hip Y decrease to count as a lift
            rise_window_sec: Max seconds for the lift to complete
            buffer_before: Seconds to include before detected lift
            buffer_after: Seconds to include after detected lift
        """
        self.fps = fps
        self.bent_threshold = bent_threshold
        self.standing_threshold = standing_threshold
        self.min_rise = min_rise
        self.rise_window = int(rise_window_sec * fps)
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
        if len(frame_data) < 10:
            return []

        events = []
        i = 0

        while i < len(frame_data):
            # Look for bent-over position (high hip Y)
            if frame_data[i].hip_y < self.bent_threshold:
                i += 1
                continue

            # Found bent position, now look for significant rise
            start_idx = i
            start_y = frame_data[i].hip_y

            # Search for the end of the lift within the window
            best_end_idx = None
            best_rise = 0

            for j in range(i + 1, min(i + self.rise_window, len(frame_data))):
                rise = start_y - frame_data[j].hip_y  # positive = hip moved up

                if rise > best_rise:
                    best_rise = rise
                    best_end_idx = j

                # If we've reached standing position, that's definitely a lift
                if frame_data[j].hip_y < self.standing_threshold and rise > self.min_rise:
                    best_end_idx = j
                    best_rise = rise
                    break

            if best_rise >= self.min_rise and best_end_idx is not None:
                # Found a lift
                events.append(LiftEvent(
                    start_frame=frame_data[start_idx].frame,
                    end_frame=frame_data[best_end_idx].frame,
                    hip_start_y=start_y,
                    hip_end_y=frame_data[best_end_idx].hip_y,
                    duration_frames=best_end_idx - start_idx
                ))
                # Skip past this lift
                i = best_end_idx + 1
            else:
                i += 1

        return events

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
