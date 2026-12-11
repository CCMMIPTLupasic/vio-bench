# Track geometry Implementation Plan

> **For agentic workers:** use superpowers:executing-plans; final independent code review under requesting-code-review.

**Goal:** test GT-free multi-view and gyro-guided reliability of cached tracks.
**Architecture:** separate geometric predictors and offline driver; strict
prediction availability, original measurements immutable, explicit unsupported cases.
**Tech Stack:** existing Python3.9/NumPy/SciPy/evo/pytest, no dependencies added.
**Spec:** docs/superpowers/specs/2026-12-11-track-geometry.md

## Constraints / review focus
- CPU2 threads, no GPU/inference/training/paid APIs or surface-change experiments.
- Current target must not enter its own fit; pose and landmark uncertainty must
  retain shared-frame correlations and the solver's rotation chart.
- Gyro is a common uncertain rotation, not independent noise per correspondence.
- No parallax/rank/support => q=1 and explicit unavailable status.
- Score bank must check packet identity / UV / timestamps and refuse future reuse.

## Tasks
- [x] RED/GREEN projection/triangulation predictive covariance and exclusion tests.
- [x] Implement spatial folds, train-only BA pose covariance, multi-view scoring.
- [x] RED/GREEN gyro epipolar prediction, rotation uncertainty and degeneracy tests.
- [x] Implement configurable precision policies, validated score bank, CLI and
      weighted packet outputs; test immutable measurements and availability.
- [x] Fixed CPU synthetic and M3ED comparisons, GT evaluation separately;
      preserve unsupported scores/failures. Review, docs, GPU handoff and source archive.
