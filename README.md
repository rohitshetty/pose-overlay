# Deadlift Form Analyzer

A Python tool that uses pose estimation to analyze deadlift form, specifically detecting "hip shooting" - a common form breakdown where the hips rise faster than the shoulders during the lift.

## What It Does

- Processes deadlift videos and overlays a pose estimation skeleton
- Tracks hip and shoulder positions frame-by-frame
- Calculates velocity of hip and shoulder movement
- Detects frames where hips are rising faster than shoulders (hip shooting)
- Outputs an analyzed video with visual overlays:
  - Full body skeleton
  - Hip position marker (cyan circle)
  - Shoulder position marker (magenta circle)
  - White line connecting hip and shoulder (shows torso angle)
  - Velocity arrows showing direction and speed of movement

## Setup

### Prerequisites

- Python 3.8+
- A video of a deadlift (side view works best)

### Installation

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install opencv-python mediapipe numpy
```

## Usage

```bash
source venv/bin/activate
python deadlift_analyzer.py <video_path> [output_path]
```

### Examples

```bash
# Basic usage (output will be <video_name>_analyzed.mp4)
python deadlift_analyzer.py deadlift.mp4

# Specify custom output path
python deadlift_analyzer.py deadlift.mp4 output/my_analysis.mp4
```

### Output

The script produces:
1. An analyzed video file with pose overlays
2. Console output showing detected hip-shooting frames

Example console output:
```
Analyzing: deadlift.mp4
Processed 30/1708 frames
...
Output saved to: deadlift_analyzed.mp4

--- Hip Shoot Analysis ---
Detected 10 potential hip-shooting frames:
  Frame 33: hip velocity 0.3180 vs shoulder -0.0179
  Frame 34: hip velocity 0.0215 vs shoulder -0.0117
```

## How It Works

### Pose Estimation (MediaPipe)

The script uses [MediaPipe Pose](https://google.github.io/mediapipe/solutions/pose.html) for human pose estimation. MediaPipe detects 33 body landmarks in real-time.

Key settings used:
- `model_complexity=2` - Highest accuracy model (0, 1, or 2 available)
- `min_detection_confidence=0.5` - Minimum confidence for initial detection
- `min_tracking_confidence=0.5` - Minimum confidence for tracking between frames

### Landmark Tracking

The script tracks these specific landmarks:
- `LEFT_HIP` and `RIGHT_HIP` - averaged for hip center position
- `LEFT_SHOULDER` and `RIGHT_SHOULDER` - averaged for shoulder center position

Coordinates are normalized (0-1) relative to frame dimensions.

### Velocity Calculation

Velocity is calculated as the change in Y position between frames:
```python
hip_velocity = prev_hip_y - curr_hip_y
shoulder_velocity = prev_shoulder_y - curr_shoulder_y
```

- Positive velocity = moving up (Y decreases in image coordinates)
- Negative velocity = moving down

### Hip Shoot Detection

Hip shooting is detected when:
1. Hip velocity > 0.01 (hips are moving up)
2. Hip velocity > shoulder velocity + threshold (0.02 default)

This means hips are rising significantly faster than shoulders - a form breakdown.

### Visual Overlays

| Element | Color | Meaning |
|---------|-------|---------|
| Hip circle | Cyan | Center of hip position |
| Shoulder circle | Magenta | Center of shoulder position |
| Connecting line | White | Torso angle (watch for it becoming vertical) |
| Hip arrow | Cyan | Direction and speed of hip movement |
| Shoulder arrow | Magenta | Direction and speed of shoulder movement |

## Code Structure

### Functions

#### `draw_velocity_arrow(frame, x, y, velocity, color, scale, label)`
Draws an arrow on the frame showing velocity direction and magnitude.
- Arrow points up when moving up, down when moving down
- Length is proportional to velocity (clamped 10-100px)

#### `analyze_deadlift(video_path, output_path)`
Main processing function:
1. Opens video with OpenCV
2. Initializes MediaPipe Pose
3. Processes each frame:
   - Converts BGR to RGB for MediaPipe
   - Runs pose detection
   - Calculates hip/shoulder positions and velocities
   - Draws overlays
   - Writes to output video
4. Returns position data for analysis

#### `detect_hip_shoot(hip_positions, threshold)`
Post-processing analysis:
- Compares hip vs shoulder velocity across all frames
- Returns list of frames where hip shooting occurred
- Default threshold: 0.02 (normalized units)

## Tips for Best Results

1. **Camera angle**: Side view works best for detecting hip shoot
2. **Lighting**: Good, consistent lighting improves pose detection
3. **Clothing**: Fitted clothing helps landmark detection
4. **Frame rate**: Higher FPS gives smoother velocity calculations
5. **Full body visible**: Ensure hips and shoulders are in frame throughout

## Limitations

- Works best with side-view videos
- May have detection issues with loose clothing or poor lighting
- Velocity thresholds may need tuning for different video frame rates
- Single person detection only
