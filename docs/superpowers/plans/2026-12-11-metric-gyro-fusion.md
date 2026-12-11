# Metric visual + gyro dynamics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans to implement task-by-task. One final independent reviewer under requesting-code-review.

**Goal:** runnable shared-state CPU fusion of metric visual covariance and full
3D gyro with explicit temporal bias models, evaluated against frozen controls.

**Architecture:** opt-in extensions of raw-factor solver, separate covariance and
transition utilities, strict packet metadata. Preserve existing defaults.

**Tech Stack:** Python3.9, existing NumPy/SciPy/evo/pytest, no dependencies added.

**Spec:** docs/superpowers/specs/2026-12-11-metric-gyro-fusion.md

## Global Constraints

- CPU saved data only, <=2 threads; no GPU/inference/training/paid API.
- No GT during estimation; no posterior recycling or surface-change experiments.
- No calibrated-confidence, learned-model or full-route VIO claims.

## Review Focus

- Nonidentity camera/body extrinsics and gyro covariance tangent convention.
- Missing/noisy depth must not remove tracks or double-count their measurements.
- Dynamics covariance is process noise; gyro Q is measurement density, not total
  posterior covariance. Reject wrong scope and non-SPD input.
- Bias interpolation must include both endpoint columns in optimizer sparsity.
- Prefixes must slice interval arrays and reject future-available predictions.

### Task 1: Physical covariance / transition utilities

- [x] RED/GREEN tests in test_metric_inertial.py for backprojection covariance,
  analytic continuous affine transitions, gyro right-error covariance, full-axis
  rotation residual with nonidentity extrinsics.
- [x] Implement metric_inertial.py: backproject_covariance, affine_transition,
  rotation_preintegration, rotation_residual, smooth_bias_covariance.

### Task 2: Integrate optional factors and dynamics

- [x] RED/GREEN packet prefix/shape/scope and solver 3D-bias recovery tests.
- [x] Extend config.py, packet.py, bias_model.py and solver.py with explicit
  opt-in modes, exported interval dynamics and raw per-sample gyro Q.
- [x] Run existing plus new meaningful tests, review/fix, commit.

### Task 3: CPU experiments and reproducible evidence

- [x] Fixed synthetic ablations and frozen M3ED raw windows; separate evaluator,
  common support, all failures retained. Keep source visual baseline.
- [x] Review, PDF/plots/source archive, provenance and concise outcome including
  limits; commit summaries and runnable code.

Validation: 89 CPU tests; independent review found no Critical/Important issues.
240 synthetic fits qualified. Initial real grid48 fits + followup16, with72
APE/evo checks including seeds. Negative M3ED result retained; actual CT3
confidence unavailable. Report/source archive in shared reports/vio-metric-gyro-20261211.
