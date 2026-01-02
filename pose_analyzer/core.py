"""Core video processing with pose estimation overlay."""

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

from pose_analyzer.models import FrameData


# =============================================================================
# Configuration
# =============================================================================

POSE_MODEL_COMPLEXITY = 2  # 0=fast, 1=balanced, 2=accurate
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5

COLOR_HIP = (0, 255, 255)  # Cyan (BGR)
COLOR_SHOULDER = (255, 0, 255)  # Magenta (BGR)
COLOR_TORSO_LINE = (255, 255, 255)  # White (BGR)
COLOR_WARNING = (0, 0, 255)  # Red (BGR)
COLOR_FRAME_TEXT = (255, 255, 255)  # White (BGR)

MARKER_RADIUS = 12
LINE_THICKNESS = 3
ARROW_SCALE = 800
ARROW_THICKNESS = 3

# Hip shoot detection thresholds (must match analyzers/deadlift.py)
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02
HIP_SHOOT_MIN_VELOCITY = 0.01

PROGRESS_INTERVAL = 30


# =============================================================================
# Drawing Functions
# =============================================================================

def draw_frame_number(frame, frame_count: int, total_frames: int) -> None:
    """Draw frame number in top-left corner."""
    text = f"Frame: {frame_count}/{total_frames}"
    cv2.putText(
        frame, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_FRAME_TEXT, 2
    )


def draw_hip_warning_box(frame, hip_pos: tuple, width: int, height: int) -> None:
    """Draw red bounding box around hips to indicate hip shooting."""
    hip_x_px = int(hip_pos[0] * width)
    hip_y_px = int(hip_pos[1] * height)

    box_size = 60
    x1 = max(0, hip_x_px - box_size)
    y1 = max(0, hip_y_px - box_size)
    x2 = min(width, hip_x_px + box_size)
    y2 = min(height, hip_y_px + box_size)

    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_WARNING, 3)
    cv2.putText(
        frame, "HIP SHOOT", (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WARNING, 2
    )


def draw_velocity_arrow(
    frame,
    x: int,
    y: int,
    velocity: float,
    color: tuple,
    label: str = ""
) -> None:
    """Draw an arrow showing velocity direction and magnitude."""
    arrow_length = int(abs(velocity) * ARROW_SCALE)
    arrow_length = max(10, min(arrow_length, 100))

    end_y = y + int(velocity * ARROW_SCALE)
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
    """Draw pose overlays: torso line, velocity arrows, position markers."""
    hip_x_px = int(hip_pos[0] * width)
    hip_y_px = int(hip_pos[1] * height)
    shoulder_x_px = int(shoulder_pos[0] * width)
    shoulder_y_px = int(shoulder_pos[1] * height)

    cv2.line(
        frame,
        (hip_x_px, hip_y_px),
        (shoulder_x_px, shoulder_y_px),
        COLOR_TORSO_LINE,
        LINE_THICKNESS
    )

    draw_velocity_arrow(
        frame, hip_x_px, hip_y_px, -hip_velocity,
        COLOR_HIP, label=f"Hip: {hip_velocity:.3f}"
    )
    draw_velocity_arrow(
        frame, shoulder_x_px, shoulder_y_px, -shoulder_velocity,
        COLOR_SHOULDER, label=f"Shldr: {shoulder_velocity:.3f}"
    )

    cv2.circle(frame, (hip_x_px, hip_y_px), MARKER_RADIUS, COLOR_HIP, -1)
    cv2.circle(frame, (shoulder_x_px, shoulder_y_px), MARKER_RADIUS, COLOR_SHOULDER, -1)


def extract_body_positions(landmarks, mp_pose) -> tuple:
    """Extract averaged hip and shoulder positions from landmarks."""
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2

    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2

    return (hip_x, hip_y), (shoulder_x, shoulder_y)


def is_hip_shooting(hip_velocity: float, shoulder_velocity: float) -> bool:
    """Check if current velocities indicate hip shooting."""
    velocity_difference = hip_velocity - shoulder_velocity
    is_hip_rising = hip_velocity > HIP_SHOOT_MIN_VELOCITY
    is_significant_difference = velocity_difference > HIP_SHOOT_VELOCITY_THRESHOLD
    return is_hip_rising and is_significant_difference


# =============================================================================
# Video Processor
# =============================================================================

class PoseVideoProcessor:
    """Process videos with pose estimation overlay."""

    def __init__(
        self,
        model_complexity: int = POSE_MODEL_COMPLEXITY,
        min_detection_confidence: float = POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = POSE_MIN_TRACKING_CONFIDENCE
    ):
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def process(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        analyzer: Optional[str] = None
    ) -> tuple[list[FrameData], str]:
        """
        Process a video with pose estimation overlay.

        Args:
            video_path: Path to input video
            output_path: Path for output (default: <input>_analyzed.mp4)
            analyzer: Optional analyzer type ("deadlift") for real-time annotations

        Returns:
            Tuple of (frame_data_list, output_path)
        """
        mp_pose = mp.solutions.pose
        mp_draw = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if output_path is None:
            p = Path(video_path)
            output_path = str(p.parent / f"{p.stem}_analyzed{p.suffix}")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_data_list: list[FrameData] = []
        frame_count = 0
        prev_hip_y: Optional[float] = None
        prev_shoulder_y: Optional[float] = None

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        ) as pose:

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Draw frame number
                draw_frame_number(frame, frame_count, total_frames)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_frame)

                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    hip_pos, shoulder_pos = extract_body_positions(landmarks, mp_pose)

                    hip_velocity = 0.0
                    shoulder_velocity = 0.0
                    if prev_hip_y is not None:
                        hip_velocity = prev_hip_y - hip_pos[1]
                        shoulder_velocity = prev_shoulder_y - shoulder_pos[1]

                    prev_hip_y = hip_pos[1]
                    prev_shoulder_y = shoulder_pos[1]

                    frame_data_list.append(FrameData(
                        frame=frame_count,
                        hip_x=hip_pos[0],
                        hip_y=hip_pos[1],
                        shoulder_x=shoulder_pos[0],
                        shoulder_y=shoulder_pos[1],
                        hip_velocity=hip_velocity,
                        shoulder_velocity=shoulder_velocity
                    ))

                    mp_draw.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                    )

                    draw_pose_overlays(
                        frame, hip_pos, shoulder_pos,
                        hip_velocity, shoulder_velocity,
                        width, height
                    )

                    # Draw hip shoot warning if analyzer is deadlift
                    if analyzer == "deadlift" and is_hip_shooting(hip_velocity, shoulder_velocity):
                        draw_hip_warning_box(frame, hip_pos, width, height)

                out.write(frame)

                if frame_count % PROGRESS_INTERVAL == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")

        cap.release()
        out.release()

        print(f"\nOutput saved to: {output_path}")
        return frame_data_list, output_path
