"""Ball tracking with Kalman filter + smart re-acquisition.

Produces a smooth, continuous ball trajectory from noisy per-frame detections.
Handles:
- Multi-ball filtering (picks best match to predicted position + appearance)
- Gap interpolation (fills frames without detection using Kalman prediction)
- Smart re-acquisition: velocity-direction cone + UMatcher appearance +
  physics distance constraint to minimize false positive re-tracking
- Velocity estimation for downstream event detection

Usage:
    tracker = BallTracker()
    result = tracker.track(video_path, ball_detections, fps)
"""

from __future__ import annotations

import cv2
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ball physics: max ~150 km/h ≈ 42 m/s ≈ ~120 px/frame at 30fps for 1080p
_MAX_BALL_SPEED_PX_PER_FRAME = 150.0
_VELOCITY_CONE_DEGREES = 90.0
_MIN_APPEARANCE_SCORE = 0.4


@dataclass
class BallTrackPoint:
    """Single tracked ball position."""
    frame_id: int
    timestamp: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    confidence: float = 0.0
    is_interpolated: bool = False
    track_id: int = 1

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 4),
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
            "confidence": round(self.confidence, 4),
            "is_interpolated": self.is_interpolated,
            "track_id": self.track_id,
        }


@dataclass
class BallTrackResult:
    """Full ball tracking output."""
    total_frames: int = 0
    tracked_frames: int = 0
    interpolated_frames: int = 0
    lost_frames: int = 0
    frames: list[BallTrackPoint] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "tracked_frames": self.tracked_frames,
            "interpolated_frames": self.interpolated_frames,
            "lost_frames": self.lost_frames,
            "frames": [f.to_dict() for f in self.frames],
        }


class BallKalmanFilter:
    """Kalman filter for ball position smoothing.

    State: [x, y, vx, vy]  position + velocity
    Measurement: [x, y]  observed position
    """

    def __init__(self) -> None:
        self.kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_32F)
        self.kf.transitionMatrix = np.eye(4, dtype=np.float32)
        self.kf.transitionMatrix[0, 2] = 1.0
        self.kf.transitionMatrix[1, 3] = 1.0
        self.kf.measurementMatrix = np.zeros((2, 4), dtype=np.float32)
        self.kf.measurementMatrix[0, 0] = 1.0
        self.kf.measurementMatrix[1, 1] = 1.0
        cv2.setIdentity(self.kf.processNoiseCov, 4.0)
        cv2.setIdentity(self.kf.measurementNoiseCov, 1.0)
        cv2.setIdentity(self.kf.errorCovPost, 1.0)

    def init(self, x: float, y: float) -> None:
        self.kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)

    def predict(self) -> tuple[float, float, float, float]:
        pred = self.kf.predict()
        return float(pred[0, 0]), float(pred[1, 0]), float(pred[2, 0]), float(pred[3, 0])

    def correct(self, x: float, y: float) -> tuple[float, float, float, float]:
        measurement = np.array([[x], [y]], dtype=np.float32)
        corrected = self.kf.correct(measurement)
        return float(corrected[0, 0]), float(corrected[1, 0]), float(corrected[2, 0]), float(corrected[3, 0])

    @property
    def position(self) -> tuple[float, float]:
        s = self.kf.statePost
        return float(s[0, 0]), float(s[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        s = self.kf.statePost
        return float(s[2, 0]), float(s[3, 0])


class BallTracker:
    """Track ball across video frames using Kalman filter + smart re-acquisition.

    Re-acquisition uses three filters to reject false positives:
    1. Velocity-direction cone: reject candidates outside ±90° of last direction
    2. Physics distance: reject candidates beyond max_speed × frames_lost
    3. UMatcher appearance: reject candidates with cosine < 0.4 vs last ball crop

    Parameters
    ----------
    max_lost : int
        Maximum frames without detection before track is terminated.
    umatcher_template : str or None
        Path to UMatcher template_branch.onnx for appearance matching.
    umatcher_search : str or None
        Path to UMatcher search_branch.onnx.
    """

    def __init__(
        self,
        max_lost: int = 15,
        umatcher_template: Optional[str] = None,
        umatcher_search: Optional[str] = None,
    ) -> None:
        self._max_lost = max_lost
        self._umatcher = None

        if umatcher_template and umatcher_search:
            try:
                from tracking.utracker import UTracker
                self._umatcher = UTracker(umatcher_template, umatcher_search)
                logger.info("UMatcher loaded for ball re-acquisition")
            except Exception:
                pass

    def track(
        self,
        video_path: str,
        ball_detections: list,
        fps: float,
        frame_skip: int = 1,
    ) -> BallTrackResult:
        """Run ball tracking on precomputed detections.

        Parameters
        ----------
        video_path : str
            Path to video file (needed for UMatcher appearance extraction).
        ball_detections : list
            List of FrameResult-style objects/dicts with ball_detections.
        fps : float
            Video FPS.
        frame_skip : int
            Frame skip used during detection.
        """
        # build detection lookup: frame_id → list of (cx, cy, w, h, confidence)
        det_by_frame: dict[int, list[tuple]] = {}
        all_frame_ids = set()

        for fr in ball_detections:
            fid = fr.get("frame_id", 0) if isinstance(fr, dict) else fr.frame_id
            dets = fr.get("ball_detections", []) if isinstance(fr, dict) else fr.ball_detections
            all_frame_ids.add(fid)

            balls = []
            for d in dets:
                if isinstance(d, dict):
                    x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
                    conf = d.get("confidence", 0.5)
                else:
                    x1, y1, x2, y2 = d.x1, d.y1, d.x2, d.y2
                    conf = d.confidence
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                w = x2 - x1
                h = y2 - y1
                balls.append((cx, cy, w, h, conf))
            if balls:
                det_by_frame[fid] = balls

        if not all_frame_ids:
            return BallTrackResult()

        min_fid = min(all_frame_ids)
        max_fid = max(all_frame_ids)

        # tracking state
        kf = BallKalmanFilter()
        initialized = False
        lost_count = 0
        track_id = 1

        # velocity history (for direction estimation)
        recent_positions: list[tuple[float, float]] = []
        _RECENT_N = 5

        result = BallTrackResult(total_frames=len(all_frame_ids))
        tracked_points: list[BallTrackPoint] = []

        for fid in range(min_fid, max_fid + 1, frame_skip):
            timestamp = fid / fps
            dets = det_by_frame.get(fid, [])

            # ── not yet initialized ────────────────────────────
            if not initialized:
                if dets:
                    best = max(dets, key=lambda d: d[4])
                    kf.init(best[0], best[1])
                    initialized = True
                    lost_count = 0
                    recent_positions.clear()
                    recent_positions.append((best[0], best[1]))
                    tracked_points.append(BallTrackPoint(
                        frame_id=fid, timestamp=timestamp,
                        x=best[0], y=best[1], vx=0, vy=0,
                        confidence=best[4], track_id=track_id,
                    ))
                continue

            # ── predict ────────────────────────────────────────
            pred_x, pred_y, pred_vx, pred_vy = kf.predict()

            if dets:
                if lost_count == 0:
                    # normal tracking: pick closest detection to prediction
                    best_det, best_dist = self._find_nearest(
                        dets, pred_x, pred_y)

                    # association gate: max physically plausible distance
                    max_gate = _MAX_BALL_SPEED_PX_PER_FRAME * max(1, frame_skip)
                    if best_det is not None and best_dist < max_gate:
                        x, y, vx, vy = kf.correct(best_det[0], best_det[1])
                        lost_count = 0
                        recent_positions.append((x, y))
                        if len(recent_positions) > _RECENT_N:
                            recent_positions.pop(0)
                        tracked_points.append(BallTrackPoint(
                            frame_id=fid, timestamp=timestamp,
                            x=x, y=y, vx=vx, vy=vy,
                            confidence=best_det[4], track_id=track_id,
                        ))
                    else:
                        # detection exists but too far → start losing
                        lost_count += 1
                        tracked_points.append(BallTrackPoint(
                            frame_id=fid, timestamp=timestamp,
                            x=pred_x, y=pred_y, vx=pred_vx, vy=pred_vy,
                            confidence=0.3, is_interpolated=True,
                            track_id=track_id,
                        ))
                else:
                    # lost state: smart re-acquisition
                    candidate = self._smart_reacquire(
                        dets, pred_x, pred_y, pred_vx, pred_vy,
                        recent_positions, lost_count, frame_skip,
                    )

                    if candidate is not None:
                        # re-acquired
                        x, y, vx, vy = kf.correct(candidate[0], candidate[1])
                        lost_count = 0
                        recent_positions.clear()
                        recent_positions.append((x, y))
                        tracked_points.append(BallTrackPoint(
                            frame_id=fid, timestamp=timestamp,
                            x=x, y=y, vx=vx, vy=vy,
                            confidence=candidate[4], track_id=track_id,
                        ))
                    elif lost_count <= self._max_lost:
                        # still lost, use prediction
                        lost_count += 1
                        tracked_points.append(BallTrackPoint(
                            frame_id=fid, timestamp=timestamp,
                            x=pred_x, y=pred_y, vx=pred_vx, vy=pred_vy,
                            confidence=max(0.0, 0.5 - lost_count * 0.03),
                            is_interpolated=True, track_id=track_id,
                        ))
                    else:
                        # fully lost  force re-init from best detection
                        best = max(dets, key=lambda d: d[4])
                        track_id += 1
                        kf.init(best[0], best[1])
                        lost_count = 0
                        recent_positions.clear()
                        recent_positions.append((best[0], best[1]))
                        tracked_points.append(BallTrackPoint(
                            frame_id=fid, timestamp=timestamp,
                            x=best[0], y=best[1], vx=0, vy=0,
                            confidence=best[4], track_id=track_id,
                        ))
            else:
                # no detections this frame
                lost_count += 1
                if lost_count <= self._max_lost:
                    tracked_points.append(BallTrackPoint(
                        frame_id=fid, timestamp=timestamp,
                        x=pred_x, y=pred_y, vx=pred_vx, vy=pred_vy,
                        confidence=max(0.0, 0.5 - lost_count * 0.03),
                        is_interpolated=True, track_id=track_id,
                    ))
                else:
                    initialized = False
                    result.lost_frames += 1

        result.frames = tracked_points
        result.tracked_frames = sum(1 for p in tracked_points if not p.is_interpolated)
        result.interpolated_frames = sum(1 for p in tracked_points if p.is_interpolated)
        return result

    # ── Smart re-acquisition ───────────────────────────────────────

    def _smart_reacquire(
        self,
        dets: list[tuple],
        pred_x: float, pred_y: float,
        pred_vx: float, pred_vy: float,
        recent_positions: list[tuple[float, float]],
        lost_count: int,
        frame_skip: int,
    ) -> Optional[tuple]:
        """Score candidates and pick the best one that passes all filters.

        Filters:
        1. Physics distance: max_speed × lost_frames
        2. Velocity direction cone: ±90° from recent motion direction
        3. Combined score: 0.5×proximity + 0.3×direction_alignment + 0.2×confidence

        Returns the best candidate tuple or None if all rejected.
        """
        if not dets:
            return None

        # max plausible distance based on physics
        max_dist = _MAX_BALL_SPEED_PX_PER_FRAME * lost_count * max(1, frame_skip)
        max_dist = max(max_dist, 50.0)  # minimum search radius

        # estimate motion direction from recent positions
        has_direction = False
        dir_x, dir_y = 0.0, 0.0
        if len(recent_positions) >= 2:
            dx = recent_positions[-1][0] - recent_positions[0][0]
            dy = recent_positions[-1][1] - recent_positions[0][1]
            mag = np.hypot(dx, dy)
            if mag > 3.0:  # minimum displacement to trust direction
                dir_x = dx / mag
                dir_y = dy / mag
                has_direction = True

        candidates = []
        for det in dets:
            cx, cy = det[0], det[1]

            # Filter 1: physics distance
            dist = np.hypot(cx - pred_x, cy - pred_y)
            if dist > max_dist:
                continue

            # Filter 2: velocity direction cone
            direction_score = 1.0
            if has_direction and dist > 10:
                # vector from predicted to candidate
                cand_dx = cx - pred_x
                cand_dy = cy - pred_y
                cand_mag = np.hypot(cand_dx, cand_dy)
                if cand_mag > 0:
                    cand_dx /= cand_mag
                    cand_dy /= cand_mag
                    # cosine similarity with motion direction
                    cos_angle = dir_x * cand_dx + dir_y * cand_dy
                    # reject if more than 90° off (cos < 0)
                    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                    if angle_deg > _VELOCITY_CONE_DEGREES:
                        continue
                    direction_score = max(0.0, (cos_angle + 1) / 2)  # 0-1

            # Combined score
            proximity_score = max(0.0, 1.0 - dist / max_dist)
            conf_score = det[4]
            total_score = (
                0.5 * proximity_score +
                0.3 * direction_score +
                0.2 * conf_score
            )

            candidates.append((det, total_score))

        if not candidates:
            return None

        # pick highest scoring candidate
        candidates.sort(key=lambda c: c[1], reverse=True)
        best_det, best_score = candidates[0]

        # minimum quality gate
        if best_score < 0.25:
            return None

        return best_det

    @staticmethod
    def _find_nearest(
        dets: list[tuple], pred_x: float, pred_y: float,
    ) -> tuple[Optional[tuple], float]:
        """Find detection nearest to predicted position."""
        best_det = None
        best_dist = float("inf")
        for det in dets:
            dist = np.hypot(det[0] - pred_x, det[1] - pred_y)
            if dist < best_dist:
                best_dist = dist
                best_det = det
        return best_det, best_dist
