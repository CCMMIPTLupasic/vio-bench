# Gyro and depth as an observation check

This opt-in mode changes observation weights before visual/depth BA. It does
not replace CoTracker coordinates, initialize the pose, add an IMU pose factor,
integrate accelerometer velocity, or modify the source-query/raw-track caches.
Default execution is unchanged.

For a source pixel `u_i` with recorded optical Z, `X_i = Z_i K_i^-1 u_i`.
Gyro gives `R_ji`, mapping camera i vectors into camera j. A single metric
translation is fitted robustly from `u_j ~ project(R_ji X_i + t_ji)`. The
translation is only an internal consistency model; its estimate is not fed
back as a new pose measurement. Residuals set soft weights in `[0.05, 1]`.
Pixel noise, source-depth precision and a small-angle rotation uncertainty
floor enter a diagonal residual-variance approximation. These are explicit
assumptions, not calibrated uncertainty or independent sensor samples.

The 2D track of each point remains the image measurements. Robot trajectory
shape comes from optimizing camera poses and source inverse depths against
these weighted image/depth observations. It is not a gyro-integrated path.
In particular, projection under rotation alone is NOT an expected full flow:
near points have legitimate translation parallax, which must remain in use.

Usage alongside the existing tracked-depth configuration:

```
--mode rgbd --rgbd-depth-observations tracked --track-filter common
--tracker cached --track-gyro-config /path/to/gyro-track.json
```

`--tracker cotracker3` is supported too. `--dump-track-gyro` optionally stores
derived `(point_id * timeline_length + target_frame, weight)` arrays once per
prediction. The mode is deliberately separate from `rgbd_gyro`/`stereo_imu`
so a first ablation does not conflate track weighting with pose factors.

Configuration (example values only, substitute verified calibration):

```json
{
  "schema": "vio-bench.gyro-track.v1",
  "timestamp_units": "ns",
  "gyro_units": "rad/s",
  "T_imu_cam": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "gyro_bias_rad_s": [0,0,0],
  "time_offset_s": 0,
  "max_gap_s": 0.02,
  "geometry": {"pixel_sigma_px": 1.5, "rotation_sigma_rad": 0.01}
}
```

`T_imu_cam` maps camera coordinates into the gyro frame, including the optical
frame convention. `imu_timestamp + time_offset_s` uses the camera clock.
Bias is explicitly configured: no initial-segment mean is silently subtracted.
No gyro is extrapolated before/after its coverage. A gap, insufficient metric
support (default 12 points, 60% consensus), fewer than four occupied 4x4 cells
in either image, or a poorly conditioned translation causes neutral weights.
Per-query birth times/depths are respected, including backward tracks.

The transform is supplied separately from the frozen RGB-D intrinsics manifest
and raw-cache identity. `--preflight-only` validates it without importing torch
or a model, reports partial IMU coverage, and requires at least one usable
camera interval. The original first image is retained if gyro starts later.

Weights are generated once per raw-track prediction, with bounded history for
older active BA edges. BA looks up weights by source-point identity and target
frame. They scale the image factor and the recorded depth at that same target
pixel. The source birth-depth prior is unchanged. No independent second motion
factor is synthesized from the same visual/gyro observations.

Limitations: systematic calibration/bias errors, coherent wrong matches, moving
plants forming the dominant consensus, or an assumed noise floor can still make
weights misleading. Neutral fallback cannot validate a bad visual trajectory.
The implementation has CPU geometry/adapter tests; no TerraSentia trajectory
accuracy gain or GPU runtime is established for this mode yet.
