# Pose Analyzer

Pose estimation toolkit using MediaPipe. Overlays skeleton tracking on videos and supports pluggable exercise analyzers.

## Setup

```bash
source venv/bin/activate
```

Dependencies: `opencv-python`, `mediapipe`, `numpy`

## Usage

```bash
# Pose overlay only
python -m pose_analyzer video.mp4

# With deadlift analysis
python -m pose_analyzer --analyzer deadlift video.mp4

# Custom output
python -m pose_analyzer -a deadlift video.mp4 -o output.mp4
```

## Package Structure

```
pose_analyzer/
├── __init__.py
├── __main__.py          # CLI
├── core.py              # Video processing + pose overlay
├── models.py            # FrameData, AnalysisEvent
└── analyzers/
    ├── base.py          # BaseAnalyzer interface
    └── deadlift.py      # Hip shoot detection
```

## Coordinate System

- MediaPipe returns normalized coordinates (0-1)
- Y=0 is top, Y=1 is bottom
- Velocity: `prev_y - curr_y` (positive = moving up)

## Adding Analyzers

1. Create file in `pose_analyzer/analyzers/`
2. Inherit from `BaseAnalyzer`
3. Implement `name`, `analyze()`, `print_report()`
4. Register in `__main__.py` ANALYZERS dict

## Configuration

In `core.py`:
```python
POSE_MODEL_COMPLEXITY = 2     # 0=fast, 2=accurate
COLOR_HIP = (0, 255, 255)     # Cyan
COLOR_SHOULDER = (255, 0, 255) # Magenta
```

In `analyzers/deadlift.py`:
```python
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02
HIP_SHOOT_MIN_VELOCITY = 0.01
```

## Visual Elements

- Cyan circle + arrow = Hip
- Magenta circle + arrow = Shoulder
- White line = Torso (hip to shoulder)
- MediaPipe skeleton overlay
