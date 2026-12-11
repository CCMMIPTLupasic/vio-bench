# GPU geometry study: execution amendment, 11 December 2026

User explicitly authorizes GPU experiments and selects **3 hours GPU**.
Session: 09:02:36–12:02:36 UTC, aggregate GPU-child wall bound10800s, sequential,
CUDA allocator at most10240MiB on the idle16GiB RTX5060Ti, CPU2 per numerical
process. Initial6GiB cap increased before models: existing native M3ED peak8.9GB;
this is a resource ruling, not GT tuning. No paid resources or system driver
changes. Existing matched580.178.04 userspace libraries are scoped to our jobs.

This supersedes the earlier code-only/no-GPU constraint for this session.
Use executing-plans inline, verification-before-completion, one independent
requesting-code-review of new code. Do not duplicate old completed tracker smokes.

## Fixed design, before new GT evaluation

- Fresh native SP+CT3 registered-depth captures: M3ED240 frames; FoMo winter and
  summer600 each; Rosario, ROVER Garden/Park, TerraSentia240 each. Same seeds,
  canonical calibration/noise per source, grayscale, SP100, deterministic BA.
- Frozen12-frame windows at starts0,12,24,...; latest raw confidence/UV revision
  available by each window end. Preserve unsupported/failed exports. Source IDs
  stay `source_frame * patches + slot`. No GT-selected windows.
- Multiview cross-fit and uncertain-gyro epipolar policies remain pre-registered
  defaults. CPU pose fit24 landmarks,160 nfev, pixel sigma1.5, no direct CT3
  confidence->variance scaling in geometry (`confidence/depth power0`). Actual
  CT3 score is retained. Gyro prior/noise come from the original sidecar.
- Baseline seed contains full-capture future context; score availability is at
  least full-capture end. **Offline experiment, no online/causal VIO claim.**
- Candidate list frozen before GT: neutral native control, soft CT3 target-depth
  confidence, multiview/gyro pixel-only and joint pixel+depth, combined joint.
  Optional depth-only controls isolate loss of metric anchors; optional existing
  image-supported factor tests hypothesis1 separately with bounded CPU work.
- Same query/track caches for every native replay. New native adapter changes
  information only, once for pixel/depth. UV, raw confidence, birth anchors,
  noise/Huber settings stay fixed. Queries/unknown/revised pixels keep q1.
- Exact capture hashes, strict IDs/UV, reject reindexed buffers and incompatible
  graph/image adapter combinations. Native integration is now implemented and
  must pass actual CUDA/control parity before interpretation.
- No qualified numeric gyro for TerraSentia => do not synthesize gyro arrays;
  report the geometry export unavailable. Confidence/image-only native controls
  can still run there. Preserve the dataset's GNSS-XY limitations.
- Compare capture/control exact timestamps and pose parity (translation1e-6m,
  angle1e-6rad). Report parity failures separately; never tune to obtain a winner.
- Separate evaluator reads GT only after estimation, SE3 scale1 on common distinct
  timestamp support. Preserve sensor point/lever-arm mapping and all failures.
  No unqualified3D APE for GNSS-XY records or averages across incompatible protocols.
- ClearML metrics-event quota is full. Job receipts/JSON/trajectory artifacts and
  local SHA manifests remain authoritative; do not buy resources to bypass quota.

## Task ledger

- [x] Gateway/SSH/host identity verified, no local VPN.
- [x] Driver/kernel mismatch diagnosed; existing private libraries qualified.
- [x] Read previous10Dec results; no duplicate SceneTracker/DELTA smoke.
- [x] Separate session/runtime/source snapshots, authorisation and capture plan.
- [x] Start seven sequential native captures with mutex/time/disk bounds and ClearML.
- [x] Add tested fixed-window export, actual confidence, seed-availability contracts.
- [x] Add strict native bank and standard BA hook; independent review,110 CPU tests.
- [x] Export/score across datasets, preserve all unsupported windows and source hashes.
- [x] Run native cached control/parity and matched candidates; 46 replays done,14 not run for calibration/budget; original deadline unchanged.
- [x] Separate GT evaluation, report PDF/plots/source archive and commit final code. Cold reconstruction reproduces native/CPU metrics and all9 PNG pages exactly.

Remote root `/home/andreyostanin/vb/track-geometry-20261211-090236`.
Local evidence `/Users/higz/higz/reports/vio-gpu-session-20261211`.
