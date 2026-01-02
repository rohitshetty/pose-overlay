# Claude Guidance for Pose Estimation Project

## Project Overview

This is a deadlift form analysis tool using MediaPipe pose estimation. The main goal is to detect "hip shooting" - when hips rise faster than shoulders during a deadlift.

## Environment Setup

Always use the virtual environment:
```bash
source venv/bin/activate
```

Dependencies are installed in venv: `opencv-python`, `mediapipe`, `numpy`

## Running the Analyzer

```bash
source venv/bin/activate && python deadlift_analyzer.py <video_path> [output_path]
```

Videos in this project:
- `VID_20251231_105434724.mp4`
- `VID_20251231_105846821.mp4`
- `deadlift_video.mp4`

Output files are named `<original>_analyzed.mp4`

## Key Concepts

### Coordinate System
- MediaPipe returns normalized coordinates (0-1)
- Y=0 is top of frame, Y=1 is bottom
- Therefore: moving UP means Y decreases (negative change)
- Velocity calculation: `prev_y - curr_y` (positive = moving up)

### Hip Shoot Detection Logic
Hip shooting detected when:
1. `hip_velocity > 0.01` (hips moving up)
2. `hip_velocity - shoulder_velocity > 0.02` (hips faster than shoulders)

### MediaPipe Landmarks Used
- `LEFT_HIP`, `RIGHT_HIP` - averaged for hip center
- `LEFT_SHOULDER`, `RIGHT_SHOULDER` - averaged for shoulder center

### Visual Elements
- Cyan = Hip (circle + arrow)
- Magenta = Shoulder (circle + arrow)
- White line = connects hip to shoulder (torso angle)
- Full skeleton overlay from MediaPipe

## Code Architecture

```
deadlift_analyzer.py
├── Constants                 # Configuration at top of file
│   ├── POSE_*               # MediaPipe settings
│   ├── HIP_SHOOT_*          # Detection thresholds
│   ├── COLOR_*              # Visual colors (BGR)
│   └── MARKER_*, LINE_*, ARROW_*  # Sizes
│
├── Data Classes
│   ├── FrameData            # Per-frame position/velocity data
│   └── HipShootEvent        # Detected hip shoot instance
│
├── Drawing Functions
│   ├── draw_velocity_arrow()    # Single arrow with label
│   └── draw_pose_overlays()     # All overlays (line, arrows, circles)
│
├── Pose Extraction
│   └── extract_body_positions() # Get hip/shoulder from landmarks
│
├── Video Processing
│   └── analyze_deadlift()       # Main processing loop
│
├── Analysis
│   └── detect_hip_shoot()       # Post-processing detection
│
└── CLI
    └── main()                   # Entry point
```

### Processing Pipeline
1. Read frame from video (OpenCV)
2. Convert BGR → RGB (MediaPipe requirement)
3. Run pose detection
4. Extract hip/shoulder landmarks
5. Calculate velocities from previous frame
6. Draw overlays (skeleton, circles, arrows, line)
7. Write frame to output video
8. After all frames: run hip shoot detection on collected data

## Common Modifications

All configuration is now in constants at the top of the file for easy tuning.

### Adjusting Detection Sensitivity
```python
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02  # Lower = more sensitive
HIP_SHOOT_MIN_VELOCITY = 0.01        # Min hip movement to consider
```

### Changing Visual Overlays
```python
COLOR_HIP = (0, 255, 255)           # Cyan (BGR format)
COLOR_SHOULDER = (255, 0, 255)      # Magenta
COLOR_TORSO_LINE = (255, 255, 255)  # White

MARKER_RADIUS = 12
LINE_THICKNESS = 3
ARROW_SCALE = 800
ARROW_THICKNESS = 3
```

### MediaPipe Settings
```python
POSE_MODEL_COMPLEXITY = 2            # 0=fast, 1=balanced, 2=accurate
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5
```

### Data Classes
Use `FrameData` and `HipShootEvent` dataclasses instead of raw dicts:
```python
@dataclass
class FrameData:
    frame: int
    hip_y: float
    shoulder_y: float
    hip_shoulder_ratio: float
    hip_velocity: float
    shoulder_velocity: float
```

## Performance Notes

- Processing ~1500 frames takes ~2-3 minutes on GTX 1650
- `model_complexity=2` is most accurate but slowest
- Can run multiple videos in parallel (separate processes)

## Removed Features (for reference)

Previously had but removed for simplicity:
- Side panel with real-time metrics
- Velocity graph overlay
- Color warning overlays (green/yellow/red borders)
- Frame counter display

These can be re-added if needed - check git history or ask for implementation.
