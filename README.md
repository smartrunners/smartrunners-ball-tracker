# ballkf

Ball tracking with Kalman filter + smart re-acquisition for football video.

Produces a smooth, continuous ball trajectory from noisy per-frame detector
output. Handles dropped frames, multi-ball false positives, and track loss
with a three-filter re-acquisition strategy.

Developed in-house at [Smart Runners](https://smartrunners.ai).

## Why this exists

Raw detector output on broadcast football footage is not good enough for
downstream analytics. A typical per-frame ball detector produces:

- **Dropped frames**  ~20-40% of frames have no detection
- **Double detections**  logos, referee equipment, crowd elements trigger false positives
- **Jumpy output**  positions jitter frame-to-frame even when detections are valid
- **Sudden jumps**  on camera cuts, different object detected as "ball"

`ballkf` sits between the detector and your downstream code (pitch map,
heatmap, event detection) and produces a clean, smooth, continuous trajectory.

## How it works

1. **Kalman filter** with constant-velocity motion model. State: `[x, y, vx, vy]`.
   Measurement: `[x, y]`.
2. **Association**  picks the detection closest to the Kalman prediction,
   within a physically plausible distance gate.
3. **Gap interpolation**  when the detector misses a frame, predicts forward
   from velocity. Frames are flagged `is_interpolated=True`.
4. **Smart re-acquisition**  when lost for too many frames, evaluates new
   candidates through three filters:
   - Physics distance (max ball speed × lost frames)
   - Velocity-direction cone (±90° from recent motion)
   - Appearance similarity via UMatcher (optional, if ONNX models provided)

## Install

```bash
pip install ballkf
# optional: with UMatcher appearance support
pip install "ballkf[umatcher]"
```

## Usage

```python
from ballkf import BallTracker

tracker = BallTracker(max_lost=15)
result = tracker.track(
    video_path="match.mp4",
    ball_detections=frame_results,   # [{frame_id, ball_detections: [...]}, ...]
    fps=30.0,
    frame_skip=1,
)

for point in result.frames:
    print(f"frame={point.frame_id} x={point.x:.1f} y={point.y:.1f} "
          f"vx={point.vx:.1f} interp={point.is_interpolated}")
```

## Output

```python
BallTrackResult(
    total_frames=9494,
    tracked_frames=4200,      # from detections
    interpolated_frames=800,  # Kalman-predicted
    lost_frames=12,
    frames=[
        BallTrackPoint(frame_id=0, timestamp=0.0, x=450.2, y=312.7,
                       vx=0.0, vy=0.0, confidence=0.92,
                       is_interpolated=False, track_id=1),
        ...
    ]
)
```

## Constants worth knowing

- `_MAX_BALL_SPEED_PX_PER_FRAME = 150.0`  max physically plausible speed
  (approximates ~150 km/h ball at typical broadcast resolution and framerate).
  Tuned against real footage.
- `_VELOCITY_CONE_DEGREES = 90.0`  half-angle of the direction cone for
  candidate filtering after track loss.
- `_MIN_APPEARANCE_SCORE = 0.4`  cosine threshold for UMatcher appearance
  check during re-acquisition.

## License

See `LICENSE`.
