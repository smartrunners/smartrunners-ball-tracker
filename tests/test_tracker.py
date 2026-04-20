"""Basic smoke tests for ballkf."""

import numpy as np

from ballkf import BallTracker, BallKalmanFilter


def test_kalman_init_and_predict():
    kf = BallKalmanFilter()
    kf.init(100.0, 300.0)
    x, y = kf.position
    assert x == 100.0
    assert y == 300.0


def test_tracker_basic_run():
    """Feed 30 synthetic detections, check output."""
    tracker = BallTracker(max_lost=5)

    fake = []
    for i in range(30):
        fid = i * 2
        dets = []
        if i % 3 != 2:  # skip every 3rd frame
            x = 100 + i * 5
            y = 300
            dets.append({
                "x1": x - 10, "y1": y - 10,
                "x2": x + 10, "y2": y + 10,
                "confidence": 0.85,
            })
        fake.append({"frame_id": fid, "ball_detections": dets})

    result = tracker.track("dummy.mp4", fake, fps=30.0, frame_skip=2)

    assert result.tracked_frames > 0
    assert result.interpolated_frames > 0
    assert len(result.frames) > 0
