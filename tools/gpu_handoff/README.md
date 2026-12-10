# GPU handoff: SceneTracker, DELTA and CT3 confidence

Joint visual + gyro-heading reference: [CPU guide](../joint_heading/README.md),
[capture/export/four-mode manifest](joint-heading.example.json). These added
replays use CPU and raw-factor BA; native capture remains a separate GPU job.

Prepared code only: **no GPU host was contacted and no CUDA computation was run**.
CUDA paths were checked with PyTorch meta tensors and API doubles; real pretrained
regression checks use CPU. Actual CUDA compatibility/performance remains unverified.

## First execution: the packaged RGB-D smoke

The full archive contains pinned model sources, verified checkpoints and the same
10-frame/8-point FoMo input used for the CPU trials. From its root:

```bash
# New raw-model environment; Python3.10-3.12. Does not change the native VIO env.
python3 tools/gpu_handoff/bootstrap.py --python python3.11 --execute
.venv-trackers/bin/python tools/gpu_handoff/assets.py --root assets --verify
# Configure ClearML with the operator's existing credentials; never put them here.
.venv-trackers/bin/clearml-init
.venv-trackers/bin/python tools/gpu_handoff/run_matrix.py --manifest tools/gpu_handoff/smoke.json --check-inputs
# Only in a later session with actual GPU execution authorization:
.venv-trackers/bin/python tools/gpu_handoff/run_matrix.py --manifest tools/gpu_handoff/smoke.json --execute --resume
```

`clearml-init` is unnecessary if credentials are already configured for that user.
Without `--execute`, bootstrap/assets/matrix only print or write plans (except
`assets --verify`, which reads hashes). No model, CUDA or ClearML connection is
made in matrix plan mode. `--check-inputs` also checks static inputs and public
asset hashes without CUDA. A source-only Git checkout lacks the packaged input
and weights; use `assets.py --root assets --execute` to fetch the public assets
or copy the verified assets from the archive. Do not fetch full datasets again.

Pinned PyTorch2.8.0/torchvision0.23.0 CUDA12.8 follows the
[official wheel instructions](https://pytorch.org/get-started/previous-versions/).
CUDA12.8 wheels support Blackwell starting with
[PyTorch2.7](https://pytorch.org/blog/pytorch-2-7/). The target driver and GPU still
need a real check by the operator. Defaults: FP32,384x512,4 refinements,4 CPU
threads,600-second child timeout,6000MiB PyTorch allocator cap, sequential jobs.
The prepared native runner accepts this explicit cap for capture and replay,
within128MiB..physical memory; an omitted cap preserves the original default.
The selected device is `cuda:0` **within CUDA_VISIBLE_DEVICES**. This document and
the presence of scripts do not grant permission to execute a future GPU session.

## CT3 confidence inside the native optimizer

Copy `native.example.json` and `native-args.example.json`. Fill the native Python
environment, qualified runtime source/project root, ASL/calibration/model paths
and GT matching the requested output frame. **Copy the exact successful baseline
arguments**, including depth noise, calibration, IMU mode/sidecar, stride, range
and maximum Z. The example is a40-frame visual RGB-D template, not the current
best gyro/VIO configuration. Do not silently use its omitted noise defaults in
place of a recorded baseline. Use a new output root for another environment or
configuration; never upgrade the existing native CUDA/LEAP environment in place.

`runtime_source` must contain the complete qualified late `methods/leapvo` modules;
`project_root` provides its `landmarks.flowcache` helpers. The full archive includes
a dated `reference-runtime` snapshot and hashes for inspection/reproduction of
the tested patch contracts. It does not replace your canonical runtime. The
strict preparer fails if source anchors differ. LEAP-VO's compiled extensions,
CoTracker3, SuperPoint and their native checkpoints must already work in the
specified native environment; the separate raw-model bootstrap does not build them.

```bash
.venv-trackers/bin/python tools/gpu_handoff/run_matrix.py --manifest my-native.json --check-inputs
.venv-trackers/bin/python tools/gpu_handoff/run_matrix.py --manifest my-native.json --execute --resume
```

For each native trial the script prepares a separate runtime, captures SP+CT3 with
raw confidence, then replays the **same query/track caches** for cached control,
soft `c**1`, and thresholds0.3/0.5/0.7/0.9. Scope remains missing-birth by default;
edit the versioned policy JSON before a new experiment to change it. Recorded
visual weights, initial depths, robust normalization and baseline arguments stay
fixed. Capture must produce actual confidence-bearing NPZs before replays start.

APE uses **the intersection of associated GT timestamps across capture and all
six replays**, then separate rigid SE3 alignment with scale fixed1. It reports
position error only; no orientation GT is fabricated. Each estimate pose is
associated at most once, even with denser GT timestamps. Before interpreting it,
ensure estimate and GT refer to the same body/camera/prism point; preserve the
baseline's verified transform/lever-arm preparation. Too little common support
fails instead of producing an apparent winner. Compare capture vs cached control
for replay parity before interpreting candidate changes.

Optional `raw_window` exports one full cache window for SceneTracker/DELTA using
the qualified registered-depth provider. Both receive identical source queries
with measured source depth; IDs and retained source/cache indices stay explicit.
Missing source depth/padding is removed from this **raw comparison subset**;
the native CT3 confidence sweep keeps the original query set. Depth holes fail
unless `hole_policy: nearest` explicitly fills the network input. Filled values
and initializations are not certified depth measurements. Source Z sampling
inside SceneTracker/DELTA can differ. These remain raw tracker trials, not
SceneTracker/DELTA integrated into VIO. Export refuses guessed frame indices when
the native trajectory no longer maps to the selected ASL prefix.

Add native trial entries with distinct IDs for ROVER Park/Garden, M3ED, Rosario,
TerraSentia and FoMo summer/winter. Each entry supplies its own successful base
args file and GT. No dataset-specific calibration/noise is guessed. Start with
a small bounded prefix before scheduling full sequences. `plan.json` and
`commands.txt` show every command and its timeout before execution.

## Results, failures and resumption

All jobs run sequentially with per-job ClearML tasks, parameters, logs and small
artifacts. ClearML/framework autoconnection is disabled; it does not change model
or CLI parameters. No credentials/environment secrets are exported. Cache/model
directories are not uploaded automatically. Configure online ClearML before
execution; logging setup failure prevents the child from launching.

`--resume` skips a completed job only when command/input hashes and output hashes
match. Failed attempts are retained under `failed-attempts/` before retry. Changed
successful inputs/outputs require inspection and a new output root; they are not
silently reused or overwritten. A prior `running` record requires inspecting its
PID before retrying so a second GPU process is not started. The runner kills the
child process group on timeout or interruption. Default `stop_on_failure:true`
stops the batch; false allows independent jobs while failed dependencies block.
Keep the native environment fixed: fingerprints do not certify every installed
library or compiled extension. Logs/artifacts remain if a later upload fails.
Resuming a completed job with a failed upload retries logging without inference.

`summary.json`/`summary.csv` collect only recorded results, GPU memory/timing,
depth-confidence counters and comparable APE where present. Regenerate without
models or GPU:

```bash
python3 tools/gpu_handoff/collect.py --root runs/native-confidence-smoke
```

The collector labels raw geometry validity separately from tracking correctness
and native VIO accuracy. Historical CPU evidence is in `tools/rgbd_trackers/evidence`.

## Image-supported coordinate factors

See [the coordinate-factor guide](../track_coordinate/README.md) and
`coordinate-native.example.json`. Added variants keep raw caches fixed and compare
image correction, image+soft confidence and image+causal image-offset history.
The coordinate block is inside standard BA; target depth follows the selected
pixel. Frozen GraphVIO, the old refiner and unverified reindexed frame mappings
are explicitly unsupported. This is prepared experimental code, not measured
CUDA performance or VIO accuracy. CPU audit/temporal CLIs also run without torch.
