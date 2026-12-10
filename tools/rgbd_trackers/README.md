# SceneTracker and sparse DELTA trials

Standalone **raw-tracker** qualification, CPU by default and explicit CUDA opt-in. These are not integrated VIO
frontends and do not produce an odometry trajectory/APE. The default RGB-D model
resolution is 384x512; smaller explicit sizes are diagnostic smoke settings.

Pinned source revisions:

- [SceneTracker 826a1de](https://github.com/wwsource/SceneTracker/tree/826a1decc38eeeb417cae48c090fc3c7652d7a43)
- [DELTA 3367cda](https://github.com/snap-research/DELTA_densetrack3d/tree/3367cda1c74d19e73296165f9826b213211678dd)

Clone those sources separately and obtain their officially linked checkpoints.
No dataset, checkpoint or third-party source is included in this repository.
The runner refuses another source commit or tracked changes in model sources.
Checkpoints load with `weights_only=True` and strict state-dict matching.

## Shared input

One `.npz`, without GT/poses/IMU, used for both trackers:

| Key | Shape / meaning |
| --- | --- |
| `video` | uint8 RGB `[T,H,W,3]`, at least two frames |
| `depth_z_m` | floating `[T,H,W]`, aligned optical-Z in metres; holes <=0/nonfinite |
| `intrinsics` | `[3,3]` or `[T,3,3]`, rectified pinhole camera calibration |
| `queries` | `[N,3]` = local integer frame, x, y in original pixels |
| `point_ids` | `[N]` unique nonnegative integer IDs, identical between variants |
| `timestamps_s` | `[T]` strictly increasing |
| `depth_convention` | scalar string `optical_z_m` |
| `image_geometry` | scalar string `rectified_pinhole` |

Each source query must have measured positive depth at its nearest input pixel.
If some common SuperPoint queries fail this check, select a common qualified
subset **before both runs** and retain rejected IDs in the experiment receipt.
Do not silently reselect different points per tracker.

Depth holes fail by default. `--hole-policy nearest` explicitly fills **only the
network's depth input** from nearest valid samples in the same frame. The raw
input/mask remain intact; no filled depth is certified as measured. This changes
the input assumption and must be reported, especially at surface boundaries.
An entirely invalid frame always fails. Future BA must continue using the raw
measurement mask, not this filled network input. DELTA also derives source-query
and support-point initial Z from this input after resizing/interpolation. Those
values are model initializations, not certified raw depth measurements.

## Run

For the prepared GPU matrix, setup and operator brief see
[GPU handoff](../gpu_handoff/README.md). CUDA execution has not been tested here;
the recorded pretrained trials below used CPU. `--preflight-only` never probes
CUDA even with `--device cuda:0`.

```bash
python tools/rgbd_trackers/run.py --tracker scene \
  --source /path/to/SceneTracker --input shared-clip.npz \
  --out new-scene-preflight --preflight-only

python tools/rgbd_trackers/run.py --tracker scene \
  --source /path/to/SceneTracker --input shared-clip.npz \
  --checkpoint /path/to/scenetracker-odyssey-200k.pth --out new-scene-run

python tools/rgbd_trackers/run.py --tracker delta \
  --source /path/to/DELTA_densetrack3d --input shared-clip.npz \
  --checkpoint /path/to/densetrack3d.pth --out new-delta-run
```

Append `--device cuda:0 --cuda-memory-limit-mib 6000` for an explicitly authorized
GPU execution. There is no automatic CUDA selection or CPU fallback. A CUDA run
synchronizes timing and records device name, total/peak allocated/reserved memory.
The cap applies to PyTorch's allocator, not every allocation by the driver.

Append `--hole-policy nearest` only for an explicitly declared fill experiment.
Use `--height 128 --width 160 --iters 4 --threads 4` for a small CPU smoke;
this is not the accuracy protocol. Output directories must be new.

`receipt.json` records source/input/checkpoint hashes, options, compatibility
patches and status; `tracks.npz` stores original-pixel UV, predicted optical-Z,
camera-frame XYZ, query IDs/timestamps and native heads when available.
Camera XYZ is not a world trajectory. `geometry_valid` means only finite,
positive, in-image, post-query geometry. `measured_depth_at_prediction` is a
nearest-pixel raw-depth-support diagnostic, not occlusion confidence.

SceneTracker has **no returned visibility/confidence head**; fields stay absent.
Its UV resize follows upstream's width/height convention, while depth uses nearest
resampling to avoid blending surfaces. Clips shorter than16 internally repeat the
last frame to run its first16-frame window, then trim outputs. A source-only
compatibility patch removes its forced CUDA transfer and respects the selected device. DELTA uses its original
sparse predictor, including support points, native visibility threshold and
confidence. Its source Z is sampled internally from resized depth; SceneTracker
receives nearest-pixel source Z from the original measured map. Thus the raw
arrays/UV queries match, while native initial-depth sampling can differ.
Its annotations are postponed in an isolated runtime for Python3.9;
model arithmetic is unchanged. Scores from different trackers are not assumed
calibrated or interchangeable with CT3 confidence.

The tested local environment used Python3.9, torch2.8.0, torchvision0.23.0,
timm0.9.12, einops0.8.1 and jaxtyping0.2.36. The standalone adapters need only the
model-import dependencies, not upstream video/depth-estimator/demo stacks.
NumPy/SciPy handle input validation and explicit nearest filling. No depth network
is started automatically. Model dependencies are optional for preflight-only.

## Relationship to VIO

Public search on 10.12.2026 found no confirmed implementation combining either
of these trackers with IMU inside a VIO estimator. This is a limited search,
not evidence of priority or absence of such work. Queries included each name
with `visual inertial`, `visual-inertial`, `VIO`, `IMU`, `odometry` and `SLAM`.

DELTA's authors explicitly demonstrate camera-pose/depth estimation using
DUSt3R/MonST3R global alignment ([project page](https://snap-research.github.io/DELTA/));
that demonstration is visual reconstruction, not an IMU-fused VIO result.
SceneTracker's [paper](https://arxiv.org/abs/2403.19924) evaluates long-term scene
flow/3D tracks. Merely plugging either tracker into our graph does not establish
novelty. A later matched VIO experiment must hold depth, source points, windowing,
GT support and optimization settings fixed, and explicitly solve SceneTracker's
missing visibility policy and the correlation of predicted vs measured depth.

Confidence weighting remains an independent CT3 experiment:
[soft weighting and threshold presets](../track_confidence/README.md).
