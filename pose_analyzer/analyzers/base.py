"""Base analyzer interface for exercise-specific analysis."""

from abc import ABC, abstractmethod

from pose_analyzer.models import FrameData, AnalysisEvent


class BaseAnalyzer(ABC):
    """Abstract base class for movement analyzers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this analyzer."""
        pass

    @abstractmethod
    def analyze(self, frame_data: list[FrameData]) -> list[AnalysisEvent]:
        """
        Analyze frame data and return detected events.

        Args:
            frame_data: List of FrameData from video processing

        Returns:
            List of AnalysisEvent instances
        """
        pass

    @abstractmethod
    def print_report(self, events: list[AnalysisEvent]) -> None:
        """
        Print a human-readable report of the analysis results.

        Args:
            events: List of events from analyze()
        """
        pass
