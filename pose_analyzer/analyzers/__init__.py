"""Exercise-specific movement analyzers."""

from pose_analyzer.analyzers.base import BaseAnalyzer
from pose_analyzer.analyzers.deadlift import DeadliftAnalyzer

__all__ = ["BaseAnalyzer", "DeadliftAnalyzer"]
