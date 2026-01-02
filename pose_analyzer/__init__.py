"""
Pose Analyzer - Video pose estimation and analysis toolkit.

A modular tool for overlaying pose estimation on videos and running
exercise-specific movement analysis.
"""

from pose_analyzer.core import PoseVideoProcessor
from pose_analyzer.models import FrameData

__all__ = ["PoseVideoProcessor", "FrameData"]
