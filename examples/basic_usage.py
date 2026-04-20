"""Basic ballkf usage example."""

from ballkf import BallTracker


def main():
    # Your detector has already produced per-frame ball detections:
    # (this is normally the output of your ONNX detector, YOLOv8, etc.)
    fake_detections = [
        {
            "frame_id": 0,
            "ball_detections": [
                {"x1": 450, "y1": 300, "x2": 470, "y2": 320, "confidence": 0.92},
            ],
        },
        {
            "frame_id": 2,
            "ball_detections": [
                {"x1": 455, "y1": 302, "x2": 475, "y2": 322, "confidence": 0.88},
            ],
        },
        # ...
    ]

    tracker = BallTracker(max_lost=15)
    result = tracker.track(
        video_path="match.mp4",
        ball_detections=fake_detections,
        fps=30.0,
        frame_skip=2,
    )

    print(f"Tracked: {result.tracked_frames}")
    print(f"Interpolated: {result.interpolated_frames}")
    print(f"Lost: {result.lost_frames}")

    for point in result.frames[:5]:
        flag = "[interp]" if point.is_interpolated else ""
        print(
            f"  f={point.frame_id:4d} t={point.timestamp:5.2f}s "
            f"({point.x:.1f}, {point.y:.1f}) "
            f"vel=({point.vx:.1f}, {point.vy:.1f}) "
            f"conf={point.confidence:.2f} {flag}"
        )


if __name__ == "__main__":
    main()
