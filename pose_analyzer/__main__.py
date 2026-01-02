"""CLI entry point for pose analyzer."""

import argparse

from pose_analyzer.core import PoseVideoProcessor
from pose_analyzer.detection import LiftDetector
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

  # Auto-detect lift and trim output to just the lift
  python -m pose_analyzer --trim video.mp4

  # Trim + analyze (best for longer videos)
  python -m pose_analyzer --trim --analyzer deadlift video.mp4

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
        help="Path for output video (default: <input>_analyzed.mp4 or _trimmed.mp4)"
    )
    parser.add_argument(
        "-a", "--analyzer",
        choices=list(ANALYZERS.keys()),
        help="Run exercise-specific analysis"
    )
    parser.add_argument(
        "-t", "--trim",
        action="store_true",
        help="Auto-detect lift events and trim output to just those portions"
    )

    args = parser.parse_args()

    print(f"Processing: {args.video}")

    processor = PoseVideoProcessor()

    if args.trim:
        # Two-pass: detect lifts first, then process trimmed
        print("\nPass 1: Scanning for lift events...")
        video_info = processor.get_video_info(args.video)
        frame_data = processor.collect_data(args.video)

        detector = LiftDetector(fps=video_info["fps"])
        lift_events = detector.detect(frame_data)

        if lift_events:
            print(f"\nDetected {len(lift_events)} lift(s):")
            for i, event in enumerate(lift_events, 1):
                duration_sec = event.duration_frames / video_info["fps"]
                print(f"  Lift {i}: frames {event.start_frame}-{event.end_frame} ({duration_sec:.1f}s), hip {event.hip_start_y:.2f} -> {event.hip_end_y:.2f}")

            bounds = detector.get_trim_bounds(lift_events, video_info["total_frames"])
            trim_duration = (bounds[1] - bounds[0]) / video_info["fps"]
            print(f"\nTrimming to frames {bounds[0]}-{bounds[1]} ({trim_duration:.1f}s)")

            print("\nPass 2: Processing trimmed video...")
            frame_data, output_path = processor.process(
                args.video,
                args.output,
                frame_bounds=bounds
            )
        else:
            print("\nNo lift events detected. Processing full video...")
            frame_data, output_path = processor.process(args.video, args.output)
    else:
        # Single pass: process full video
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
