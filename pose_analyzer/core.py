"""Core video processing with pose estimation overlay."""

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

from pose_analyzer.models import FrameData


# =============================================================================
# Configuration Constants
# =============================================================================

# MediaPipe pose estimation settings
POSE_MODEL_COMPLEXITY = 2  # 0=fast, 1=balanced, 2=most accurate
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5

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
    arrow_length = int(abs(velocity) * scale)
    arrow_length = max(10, min(arrow_length, 100))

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


def extract_body_positions(landmarks, mp_pose) -> tuple:
    """
    Extract averaged hip and shoulder positions from pose landmarks.

    Args:
        landmarks: MediaPipe pose landmarks
        mp_pose: MediaPipe pose solution reference

    Returns:
        Tuple of ((hip_x, hip_y), (shoulder_x, shoulder_y)) in normalized coordinates
    """
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2

    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2

    return (hip_x, hip_y), (shoulder_x, shoulder_y)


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
        """
        Initialize the processor.

        Args:
            model_complexity: MediaPipe model complexity (0=fast, 1=balanced, 2=accurate)
            min_detection_confidence: Minimum detection confidence threshold
            min_tracking_confidence: Minimum tracking confidence threshold
        """
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def get_video_info(self, video_path: str) -> dict:
        """Get video metadata."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        info = {
            "fps": int(cap.get(cv2.CAP_PROP_FPS)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()
        return info

    def collect_data(
        self,
        video_path: str,
        quiet: bool = False
    ) -> list[FrameData]:
        """
        Collect pose data from video without writing output.

        Faster than process() when you only need the frame data
        (e.g., for lift detection before trimming).

        Args:
            video_path: Path to input video file
            quiet: If True, suppress progress output

        Returns:
            List of FrameData
        """
        mp_pose = mp.solutions.pose

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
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

                if not quiet and frame_count % PROGRESS_INTERVAL == 0:
                    print(f"Scanning {frame_count}/{total_frames} frames")

        cap.release()
        return frame_data_list

    def process(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        frame_bounds: Optional[tuple[int, int]] = None
    ) -> tuple[list[FrameData], str]:
        """
        Process a video and overlay pose estimation visualization.

        Args:
            video_path: Path to input video file
            output_path: Path for output video (default: <input>_analyzed.mp4)
            frame_bounds: Optional (start, end) frame numbers to process.
                          If provided, only frames in this range are written.

        Returns:
            Tuple of (frame_data_list, output_path)

        Raises:
            ValueError: If video cannot be opened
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

        # Determine frame range
        start_frame = 1
        end_frame = total_frames
        if frame_bounds:
            start_frame, end_frame = frame_bounds
            start_frame = max(1, start_frame)
            end_frame = min(total_frames, end_frame)

        if output_path is None:
            p = Path(video_path)
            suffix = "_analyzed" if not frame_bounds else "_trimmed"
            output_path = str(p.parent / f"{p.stem}{suffix}{p.suffix}")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_data_list: list[FrameData] = []
        frame_count = 0
        prev_hip_y: Optional[float] = None
        prev_shoulder_y: Optional[float] = None

        # Seek to start frame if trimming
        if frame_bounds and start_frame > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
            frame_count = start_frame - 1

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

                # Stop if past end frame
                if frame_bounds and frame_count > end_frame:
                    break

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

                out.write(frame)

                if frame_count % PROGRESS_INTERVAL == 0:
                    if frame_bounds:
                        print(f"Processed {frame_count - start_frame + 1}/{end_frame - start_frame + 1} frames")
                    else:
                        print(f"Processed {frame_count}/{total_frames} frames")

        cap.release()
        out.release()

        print(f"\nOutput saved to: {output_path}")
        return frame_data_list, output_path
