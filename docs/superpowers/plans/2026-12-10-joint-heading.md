# Joint Heading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prepare a runnable CPU reference and native-cache handoff for shared visual/depth/gyro-heading optimization with uncertainty and seven-second startup.

**Architecture:** Validated immutable NPZ packets feed a NumPy/SciPy reference optimizer; no compiled BA or inference dependency. Prefix replay reuses raw factors with original priors, then future capture/export and evaluation jobs fit into the existing plan-only handoff.

**Tech Stack:** Python 3.9+, NumPy, SciPy, pytest; optional existing native runtime only for exporting registered depth.

**Spec:** `docs/superpowers/specs/2026-12-10-joint-heading-design.md`.

## Global Constraints

- CPU and saved data only; no GPU host contact, CUDA or new model inference.
- No GT enters conversion or estimation. Schema/version, frame, units and availability are explicit.
- New module remains opt-in. Existing native defaults, raw queries and caches do not change.
- A calibrated heading weight is not a calibrated probability. Singular/unobservable outputs are explicit.
- Recomputed prefixes use original priors, never a repeated posterior from the same data.
- Bounded reference backend is not claimed to be a full-route native VIO replacement.

## Review Focus

Cross-correlation/double-counting of calibration uncertainty; camera/body convention and tilted heading; invalid or missing depth/confidence; availability versus observation time and seed lookahead; singular geometry/optimizer failure presented as success.

### Task 1: Validated packet and geometric factors

Files: `tools/joint_heading/packet.py`, `geometry.py`, `test_geometry.py`, `test_packet.py`.

- [ ] Write and run failing tests for immutable NPZ schema, SPD covariance, source/no-depth observations, invalid confidence and coupled pixel/depth whitening.
- [ ] Implement strict packet loading/selection and geometric residual/covariance helpers.
- [ ] Run targeted CPU tests; commit tested boundary.

Expected: malformed data fails before optimization; holes remain holes; correlated covariance equals conditional whitening.

### Task 2: Gyro model and shared reference solve

Files: `gyro.py`, `solver.py`, `config.py`, `test_solver.py`, `test_gyro.py`.

- [ ] Write failing tests for tilted integration, missing intervals, scalar heading, bias/gain identifiability and common-state optimization.
- [ ] Implement full SO(3) gyro integration, explicit configuration, raw-factor least squares, bias walk/gain prior and rank-qualified local covariance.
- [ ] Prove visual-only, fixed gyro and estimated variants on matched synthetic data; commit.

Expected: gyro affects shared poses, not a post-hoc position blend; parameter uncertainty is represented once.

### Task 3: Startup replay, real packet conversion and operator CLI

Files: `replay.py`, `convert_saved.py`, `export_native.py`, examples and CLI tests.

- [ ] Write failing tests crossing warmup, availability and replay-prefix limits, no output overwrite, honest failure/covariance status.
- [ ] Implement prefix replay from original priors, visual-output/shadow calibration and posterior diagnostics; create saved-M3ED converter with evaluation fields excluded.
- [ ] Implement native-cache export with exact frame/ID/depth/confidence association and explicit trajectory frame; run real CLI synthetic and saved-data smokes.
- [ ] Commit with receipts and limitations.

Expected: inputs do not mutate; packets without confidence require explicit nominal fallback; short windows cannot pretend to complete seven seconds.

### Task 4: Handoff integration, review and delivery

Files: `tools/gpu_handoff/jobs.py`, example manifest, `tools/joint_heading/README.md`, relevant research docs.

- [ ] Write failing plan tests for native capture → CPU export → matched variants → shared-GT APE, including file hashes and limits.
- [ ] Add opt-in jobs and examples; run plan mode with torch/CUDA imports forbidden.
- [ ] Run targeted suite and relevant existing regression tests, then independent whole-change review.
- [ ] Fix material findings with regression tests, commit, package runnable sources and commands; no inference execution.

Expected: one concrete command sequence, reproducible source archive, and explicit CPU-only qualification rather than an accuracy claim.
