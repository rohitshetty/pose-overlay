"""CLI entry point for pose analyzer."""

import argparse
import sys

from pose_analyzer.core import PoseVideoProcessor
from pose_analyzer.analyzers.base import BaseAnalyzer
from pose_analyzer.analyzers.deadlift import DeadliftAnalyzer


# Registry of available analyzers
ANALYZERS: dict[str, type[BaseAnalyzer]] = {
    "deadlift": DeadliftAnalyzer,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pose estimation video analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Just overlay pose estimation (no analysis)
  python -m pose_analyzer video.mp4

  # Overlay + deadlift form analysis
  python -m pose_analyzer --analyzer deadlift video.mp4

  # Custom output path
  python -m pose_analyzer --analyzer deadlift video.mp4 -o output.mp4

Available analyzers:
  deadlift    Detect hip shooting (hips rising faster than shoulders)
"""
    )

    parser.add_argument(
        "video",
        help="Path to input video file"
    )
    parser.add_argument(
        "-o", "--output",
        help="Path for output video (default: <input>_analyzed.mp4)"
    )
    parser.add_argument(
        "-a", "--analyzer",
        choices=list(ANALYZERS.keys()),
        help="Run exercise-specific analysis"
    )

    args = parser.parse_args()

    print(f"Processing: {args.video}")

    # Process video
    processor = PoseVideoProcessor()
    frame_data, output_path = processor.process(args.video, args.output)

    # Run analyzer if specified
    if args.analyzer:
        analyzer_class = ANALYZERS[args.analyzer]
        analyzer = analyzer_class()
        print(f"\nRunning analyzer: {analyzer.name}")
        events = analyzer.analyze(frame_data)
        analyzer.print_report(events)


if __name__ == "__main__":
    main()
