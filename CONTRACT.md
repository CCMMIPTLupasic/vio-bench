# Interface contract (shared by all components)

Research snapshot and per-variant boundaries: [methods](docs/research/METHODS.md),
[datasets](docs/research/DATASETS.md), [results](docs/research/RESULTS.md),
[reproducibility](docs/research/REPRODUCIBILITY.md). The three adapters below
describe the historical integrated baseline, not the complete research catalogue.

Methods (one per branch of VIO history):
- filter-based:      OpenVINS (MSCKF, 2020)      -> methods/openvins   (local Docker, arm64, ROS1 Noetic)
- optimization-based: ORB-SLAM3 (2021)           -> methods/orbslam3   (local Docker, arm64)
- learned hybrid:    DBA-Fusion (RA-L 2024)      -> methods/dbafusion  (Google Colab GPU + ClearML)

Data layout (data/ is gitignored, each sequence <= 5 GB on disk):
- data/<dataset>/<seq>/raw/...            original download
- data/<dataset>/<seq>/<seq>.bag          ROS1 bag with camera + IMU topics only
- data/<dataset>/<seq>/asl/mav0/cam0/data/<ns>.png, cam0/data.csv, imu0/data.csv   (EuRoC/ASL format)
- data/<dataset>/<seq>/gt_tum.txt         ground truth, TUM format, timestamps in seconds

Results:
- results/<method>/<dataset>/<seq>/traj_tum.txt (method label may carry a mode suffix, e.g. orbslam3_mono_inertial, openvins_stereo)   "t tx ty tz qx qy qz qw", t in seconds (same clock as GT), pose of IMU/body frame in the method's world frame
- results/<method>/<dataset>/<seq>/log.txt

Sanity-check dataset: EuRoC MH_01_easy (data/euroc/MH_01_easy/...), GT converted to gt_tum.txt.
Evaluation: pixi tasks in root pixi.toml call eval/*.py (evo APE/RPE, SE(3) alignment, RPE delta in meters).
Docker: each method has methods/<m>/compose.yml; root docker-compose.yml uses `include:`.

## Research-result contract

- State whether the pose belongs to camera, IMU/body, prism or antenna; transform
  to the reference point before scoring with the appropriate metric lever arm.
- For position-only GT, do not report orientation error. FoMo identity GT
  quaternions are placeholders; TerraSentia XY with assumed Z=0 is not 3D GT.
- Store source timestamps. MP4 playback FPS is not sensor timing.
- Main metric is position APE after one SE(3), scale1, on common support.
  Sim(3) and GT-derived scale/rotations are labelled diagnostic controls.
- Log processed/output/GT counts, time coverage, failures, version/config,
  depth source, consumed sensor signals and timing boundaries.
- Frozen-frontend CPU replay and native end-to-end inference are distinct runs.
  Evidence snapshots under docs/research/evidence do not include all raw inputs.
