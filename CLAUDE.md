# Claude Guidance for Pose Analyzer Project

## Project Overview

A modular pose estimation toolkit that overlays skeleton tracking on videos and supports pluggable exercise-specific analyzers. Currently includes a deadlift analyzer that detects "hip shooting" (when hips rise faster than shoulders).

## Environment Setup

Always use the virtual environment:
```bash
source venv/bin/activate
```

Dependencies: `opencv-python`, `mediapipe`, `numpy`

## Running the Analyzer

```bash
source venv/bin/activate

# Just pose overlay (no analysis)
python -m pose_analyzer video.mp4

# With deadlift analysis
python -m pose_analyzer --analyzer deadlift video.mp4

# Custom output path
python -m pose_analyzer --analyzer deadlift video.mp4 -o output.mp4
```

Videos in this project:
- `VID_20251231_105434724.mp4`
- `VID_20251231_105846821.mp4`
- `deadlift_video.mp4`

Output files are named `<original>_analyzed.mp4` by default.

## Package Structure

```
pose_analyzer/
├── __init__.py          # Package exports
├── __main__.py          # CLI entry point
├── core.py              # Generic video processing + pose overlay
├── models.py            # Shared data classes (FrameData, AnalysisEvent)
└── analyzers/
    ├── __init__.py
    ├── base.py          # BaseAnalyzer abstract class
    └── deadlift.py      # Hip shoot detection
```

## Key Concepts

### Coordinate System
- MediaPipe returns normalized coordinates (0-1)
- Y=0 is top of frame, Y=1 is bottom
- Moving UP means Y decreases (negative change)
- Velocity calculation: `prev_y - curr_y` (positive = moving up)

### Adding a New Analyzer

1. Create a new file in `pose_analyzer/analyzers/`
2. Inherit from `BaseAnalyzer`
3. Implement `name`, `analyze()`, and `print_report()`
4. Register in `__main__.py` ANALYZERS dict

Example:
```python
from pose_analyzer.analyzers.base import BaseAnalyzer
from pose_analyzer.models import FrameData, AnalysisEvent

class SquatAnalyzer(BaseAnalyzer):
    @property
    def name(self) -> str:
        return "Squat Depth Analyzer"

    def analyze(self, frame_data: list[FrameData]) -> list[AnalysisEvent]:
        # Your analysis logic
        pass

    def print_report(self, events: list[AnalysisEvent]) -> None:
        # Print results
        pass
```

### MediaPipe Landmarks Used
- `LEFT_HIP`, `RIGHT_HIP` - averaged for hip center
- `LEFT_SHOULDER`, `RIGHT_SHOULDER` - averaged for shoulder center

### Visual Elements
- Cyan = Hip (circle + arrow)
- Magenta = Shoulder (circle + arrow)
- White line = connects hip to shoulder (torso angle)
- Full skeleton overlay from MediaPipe

## Configuration

Settings are in `pose_analyzer/core.py`:

```python
# MediaPipe settings
POSE_MODEL_COMPLEXITY = 2            # 0=fast, 1=balanced, 2=accurate
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5

# Visual overlay
COLOR_HIP = (0, 255, 255)           # Cyan (BGR)
COLOR_SHOULDER = (255, 0, 255)      # Magenta
MARKER_RADIUS = 12
ARROW_SCALE = 800
```

Deadlift-specific thresholds in `pose_analyzer/analyzers/deadlift.py`:
```python
HIP_SHOOT_VELOCITY_THRESHOLD = 0.02  # Min velocity difference
HIP_SHOOT_MIN_VELOCITY = 0.01        # Min hip movement to consider
```

## Legacy Script

The original `deadlift_analyzer.py` is still present for reference but is superseded by the `pose_analyzer` package.
