"""
Deadlift Form Analyzer

Analyzes deadlift videos using MediaPipe pose estimation to detect "hip shooting" -
a common form breakdown where hips rise faster than shoulders during the lift.

Usage:
    python deadlift_analyzer.py <video_path> [output_path]
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

# =============================================================================
# Configuration Constants
# =============================================================================

# MediaPipe pose estimation settings
POSE_MODEL_COMPLEXITY = 2  # 0=fast, 1=balanced, 2=most accurate
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5

# Hip shoot detection thresholds (in normalized coordinates)
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02  # Min difference between hip and shoulder velocity
HIP_SHOOT_MIN_VELOCITY = 0.01  # Min hip velocity to consider (filters noise)

# Visual overlay settings
COLOR_HIP = (0, 255, 255)  # Cyan (BGR)
COLOR_SHOULDER = (255, 0, 255)  # Magenta (BGR)
COLOR_TORSO_LINE = (255, 255, 255)  # White (BGR)

MARKER_RADIUS = 12
LINE_THICKNESS = 3
ARROW_SCALE = 800
ARROW_THICKNESS = 3

# Progress reporting
PROGRESS_INTERVAL = 30  # Report progress every N frames


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class FrameData:
    """Position and velocity data for a single frame."""
    frame: int
    hip_y: float
    shoulder_y: float
    hip_shoulder_ratio: float
    hip_velocity: float
    shoulder_velocity: float


@dataclass
class HipShootEvent:
    """Detected hip shooting event."""
    frame: int
    hip_velocity: float
    shoulder_velocity: float
    difference: float


# =============================================================================
# Drawing Functions
# =============================================================================

def draw_velocity_arrow(
    frame,
    x: int,
    y: int,
    velocity: float,
    color: tuple,
    scale: int = ARROW_SCALE,
    label: str = ""
) -> None:
    """
    Draw an arrow showing velocity direction and magnitude.

    Args:
        frame: OpenCV image to draw on
        x: X coordinate of arrow start
        y: Y coordinate of arrow start
        velocity: Velocity value (positive = up, negative = down)
        color: BGR color tuple
        scale: Multiplier for arrow length
        label: Optional text label to display
    """
    # Clamp arrow length for visual clarity
    arrow_length = int(abs(velocity) * scale)
    arrow_length = max(10, min(arrow_length, 100))

    # Calculate end position (velocity sign determines direction)
    # Negative velocity in draw space = moving up visually
    end_y = y + int(velocity * scale)
    end_y = max(0, min(end_y, frame.shape[0]))

    cv2.arrowedLine(frame, (x, y), (x, end_y), color, ARROW_THICKNESS, tipLength=0.3)

    if label:
        cv2.putText(frame, label, (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_pose_overlays(
    frame,
    hip_pos: tuple,
    shoulder_pos: tuple,
    hip_velocity: float,
    shoulder_velocity: float,
    width: int,
    height: int
) -> None:
    """
    Draw all pose-related overlays on the frame.

    Args:
        frame: OpenCV image to draw on
        hip_pos: (x, y) normalized hip position
        shoulder_pos: (x, y) normalized shoulder position
        hip_velocity: Current hip velocity
        shoulder_velocity: Current shoulder velocity
        width: Frame width in pixels
        height: Frame height in pixels
    """
    # Convert normalized coordinates to pixel coordinates
    hip_x_px = int(hip_pos[0] * width)
    hip_y_px = int(hip_pos[1] * height)
    shoulder_x_px = int(shoulder_pos[0] * width)
    shoulder_y_px = int(shoulder_pos[1] * height)

    # Draw torso line connecting hip and shoulder
    cv2.line(
        frame,
        (hip_x_px, hip_y_px),
        (shoulder_x_px, shoulder_y_px),
        COLOR_TORSO_LINE,
        LINE_THICKNESS
    )

    # Draw velocity arrows
    draw_velocity_arrow(
        frame, hip_x_px, hip_y_px, -hip_velocity,
        COLOR_HIP, label=f"Hip: {hip_velocity:.3f}"
    )
    draw_velocity_arrow(
        frame, shoulder_x_px, shoulder_y_px, -shoulder_velocity,
        COLOR_SHOULDER, label=f"Shldr: {shoulder_velocity:.3f}"
    )

    # Draw position markers
    cv2.circle(frame, (hip_x_px, hip_y_px), MARKER_RADIUS, COLOR_HIP, -1)
    cv2.circle(frame, (shoulder_x_px, shoulder_y_px), MARKER_RADIUS, COLOR_SHOULDER, -1)


# =============================================================================
# Pose Extraction
# =============================================================================

def extract_body_positions(landmarks, mp_pose) -> tuple:
    """
    Extract averaged hip and shoulder positions from pose landmarks.

    Args:
        landmarks: MediaPipe pose landmarks
        mp_pose: MediaPipe pose solution reference

    Returns:
        Tuple of ((hip_x, hip_y), (shoulder_x, shoulder_y)) in normalized coordinates
    """
    # Average left and right hip positions
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2

    # Average left and right shoulder positions
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2

    return (hip_x, hip_y), (shoulder_x, shoulder_y)


# =============================================================================
# Video Processing
# =============================================================================

def analyze_deadlift(
    video_path: str,
    output_path: Optional[str] = None
) -> tuple[list[FrameData], str]:
    """
    Process a deadlift video and overlay pose estimation visualization.

    Tracks hip and shoulder positions to help identify if hips are shooting
    up faster than shoulders during the lift.

    Args:
        video_path: Path to input video file
        output_path: Path for output video (default: <input>_analyzed.mp4)

    Returns:
        Tuple of (frame_data_list, output_path)

    Raises:
        ValueError: If video cannot be opened
    """
    # Initialize MediaPipe
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Set default output path
    if output_path is None:
        p = Path(video_path)
        output_path = str(p.parent / f"{p.stem}_analyzed{p.suffix}")

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Tracking state
    frame_data_list: list[FrameData] = []
    frame_count = 0
    prev_hip_y: Optional[float] = None
    prev_shoulder_y: Optional[float] = None

    # Process video with pose estimation
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=POSE_MODEL_COMPLEXITY,
        min_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Run pose detection (MediaPipe requires RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark

                # Extract body positions
                hip_pos, shoulder_pos = extract_body_positions(landmarks, mp_pose)

                # Calculate velocities (positive = moving up in image space)
                hip_velocity = 0.0
                shoulder_velocity = 0.0
                if prev_hip_y is not None:
                    hip_velocity = prev_hip_y - hip_pos[1]
                    shoulder_velocity = prev_shoulder_y - shoulder_pos[1]

                # Update previous positions
                prev_hip_y = hip_pos[1]
                prev_shoulder_y = shoulder_pos[1]

                # Calculate hip-to-shoulder ratio for form analysis
                hip_shoulder_ratio = hip_pos[1] / shoulder_pos[1] if shoulder_pos[1] > 0 else 0

                # Store frame data
                frame_data_list.append(FrameData(
                    frame=frame_count,
                    hip_y=hip_pos[1],
                    shoulder_y=shoulder_pos[1],
                    hip_shoulder_ratio=hip_shoulder_ratio,
                    hip_velocity=hip_velocity,
                    shoulder_velocity=shoulder_velocity
                ))

                # Draw MediaPipe skeleton
                mp_draw.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                )

                # Draw custom overlays
                draw_pose_overlays(
                    frame, hip_pos, shoulder_pos,
                    hip_velocity, shoulder_velocity,
                    width, height
                )

            out.write(frame)

            # Report progress
            if frame_count % PROGRESS_INTERVAL == 0:
                print(f"Processed {frame_count}/{total_frames} frames")

    # Cleanup
    cap.release()
    out.release()

    print(f"\nOutput saved to: {output_path}")
    return frame_data_list, output_path


# =============================================================================
# Analysis
# =============================================================================

def detect_hip_shoot(
    frame_data_list: list[FrameData],
    threshold: float = HIP_SHOOT_VELOCITY_THRESHOLD,
    min_velocity: float = HIP_SHOOT_MIN_VELOCITY
) -> list[HipShootEvent]:
    """
    Analyze frame data to detect hip shooting events.

    Hip shooting occurs when hips rise significantly faster than shoulders,
    indicating a form breakdown in the deadlift.

    Args:
        frame_data_list: List of FrameData from video analysis
        threshold: Minimum velocity difference to flag (default: 0.02)
        min_velocity: Minimum hip velocity to consider (default: 0.01)

    Returns:
        List of HipShootEvent instances where hip shooting was detected
    """
    events: list[HipShootEvent] = []

    for i in range(1, len(frame_data_list)):
        prev = frame_data_list[i - 1]
        curr = frame_data_list[i]

        # Calculate velocity from position change
        hip_velocity = prev.hip_y - curr.hip_y
        shoulder_velocity = prev.shoulder_y - curr.shoulder_y

        # Detect hip shooting: hips rising faster than shoulders
        velocity_difference = hip_velocity - shoulder_velocity
        is_hip_rising = hip_velocity > min_velocity
        is_significant_difference = velocity_difference > threshold

        if is_hip_rising and is_significant_difference:
            events.append(HipShootEvent(
                frame=curr.frame,
                hip_velocity=hip_velocity,
                shoulder_velocity=shoulder_velocity,
                difference=velocity_difference
            ))

    return events


# =============================================================================
# CLI Entry Point
# =============================================================================

def main() -> None:
    """Main entry point for command-line usage."""
    if len(sys.argv) < 2:
        print("Usage: python deadlift_analyzer.py <video_path> [output_path]")
        print("Example: python deadlift_analyzer.py deadlift.mp4")
        sys.exit(1)

    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"Analyzing: {video_path}")
    frame_data, output = analyze_deadlift(video_path, output_path)

    # Run hip shoot detection
    print("\n--- Hip Shoot Analysis ---")
    events = detect_hip_shoot(frame_data)

    if events:
        print(f"Detected {len(events)} potential hip-shooting frames:")
        for event in events[:10]:  # Show first 10
            print(
                f"  Frame {event.frame}: "
                f"hip velocity {event.hip_velocity:.4f} "
                f"vs shoulder {event.shoulder_velocity:.4f}"
            )
        if len(events) > 10:
            print(f"  ... and {len(events) - 10} more")
    else:
        print("No significant hip shooting detected!")


if __name__ == "__main__":
    main()
