# Cross-fit geometric reliability (CPU reference)

Two configurable, GT-free target-observation **precision multipliers**:

- **Multi-view:** divide landmarks into spatial query-cell folds; estimate camera
  poses from other folds. Triangulate the held-out landmark from earlier pixels
  only; predict the current pixel. Propagate past pixel noise and correlated pose
  covariance. The point history does not update the pose fit (cut prediction).
- **Gyro epipolar:** preintegrate raw gyro with independent original bias/gain
  prior uncertainty. Fit translation direction plus a single common uncertain
  rotation from other folds. Evaluate the held-out epipolar innovation with their
  joint covariance. No depth or GT input. Reject insufficient accepted parallax,
  rank, support or excessive prediction uncertainty.

This estimates observation reliability; it does not repair UV coordinates or
estimate a new gyro-bias process. Covariances are nominal local frozen GN/IRLS,
not calibrated posteriors. Cached tracker context and seed poses may couple
observations. Holding out residuals is not a claim of statistical independence.

`Policy` controls folds, cell size, support, parallax, uncertainty limit, Student-t
parameter and minimum precision. Defaults are fixed before GT evaluation. With
innovation chi-square `d`, q=clip((nu+2)/(nu+d), q_min, 1). The same conservative
2D mapping is used for the scalar epipolar check as an explicit policy, not a
calibrated scalar Student-t likelihood. An unavailable check gives q=1; combined
q=min(q_multiview,q_gyro), not a product of independent probabilities.

Apply q once to target pixel information **and** inverse-depth precision. Keep
query anchors, raw UV, original confidence and depth samples unchanged. This
changes the strength of the measured ray/depth pair, without asserting a new
independent sensor-depth noise model. Existing confidence handling remains active.

## Run saved packets

No torch import, model inference, training or GPU required. Repository CPU
requirements must already be installed. Use a new output directory:

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
.venv/bin/python -m tools.track_geometry.run \
  --input /absolute/path/packet.npz \
  --config /absolute/path/pixel-baseline.json \
  --out /absolute/path/new-comparison
```

Config is `tools.joint_heading.config.Config` JSON with
`visual_factor="pixel_depth"`. Optional `--policy policy.json`,
`--methods multiview` or `--methods gyro`, and `--scores-only`.
The driver produces:

- `scores.npz`: strict packet hash, original association, q and score availability.
- `diagnostics.json`: every unavailable reason, fold qualification and innovations.
- `baseline.npz`, `multiview.npz`, `gyro.npz`, `combined.npz`: immutable weighted
  replay inputs (only requested variants are created).
- Corresponding replay folders with original pixel/depth likelihood, same solver
  budget, trajectory, fit/covariance status. Gyro guidance affects the weights;
  these matched replays have **no added gyro pose factors**.
- Protocol/source hashes and a completion marker. GT is not an accepted input.

Scores become available at the **end of the whole exported window**. This is
an offline fixed-lag experiment, not an online or native CUDA runtime claim.
Future-admitted observations are rejected by the driver. If present, export an
available prefix first. Score banks cannot be reused with changed UV, IDs,
config observation policy or another packet. Weighted prefixes before score
availability are rejected. Original packets must be used for earlier predictions.

## GPU handoff

Once compute access and runtime limits are granted, capture matched inputs with
raw confidence, visibility, calibration, images/depth and IMU timestamps. Use the
existing native exporter, with actual paths and calibrated up direction:

```sh
.venv/bin/python -m tools.joint_heading.export_native \
  --runtime-source /absolute/path/native-runtime \
  --asl /absolute/path/registered-asl \
  --capture /absolute/path/native-capture \
  --imu-config /absolute/path/imu-calibration.json \
  --imu-csv /absolute/path/imu.csv \
  --trajectory-frame camera --imu-timestamp-unit ns \
  --up-world 0 0 1 --max-frames 96 \
  --out /absolute/path/new-packet.npz
```

`camera`, `ns` and `(0,0,1)` are examples: set them from the capture/calibration,
never infer their truth from improved APE. The exporter checks declared frame,
extrinsics, cache identity, raw confidence and unique timestamp associations.
Do not enable nominal-confidence fallback for a confidence ablation. The
current exporter may preserve future-admitted cache rows: explicitly prefix to
an availability-qualified interval before running the driver when necessary.

Then use the CPU command above. Evaluate GT separately with
`tools.gpu_handoff.shared_ape` on identical support and scale fixed1. Preserve all
failed/non-converged windows and compare baseline parity before interpreting APE.

A native CUDA adapter for these new geometry scores is **not implemented or
qualified**. The commands export and score real caches, then run CPU reference
BA; they do not activate a hypothetical native backend flag. Native integration,
causal latency and full-route APE remain a subsequent hardware task.

Proposed capture matrix: M3ED moving + weak-parallax segments; FoMo winter and
summer; Rosario; three TerraSentia runs; ROVER. Equal routes/windows/seed/budget
for baseline, multi-view, gyro-guided, combined. Report score coverage, parallax
rejects, convergence, SE3 APE/rotation, scale and CPU/GPU timings separately.
No cross-dataset gain is established by the current M3ED packets.

## Optional image evidence

Reuse `tools/track_coordinate/` for the separate patch/feature consistency
ablation. The available M3ED packets contain no RGB images, so this check stays
off. It requires registered frames and a qualified image/track association;
synthetic image tests or another dataset's audit cannot establish M3ED quality.

CPU verification:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -m pytest -q tools/track_geometry tools/joint_heading tools/gpu_handoff
```
