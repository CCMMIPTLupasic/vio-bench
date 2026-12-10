# Reduced calibration implementation plan

Goal: CPU-test calibration parameter reduction and information-aware temporal memory.
Spec: docs/superpowers/specs/2026-12-10-reduced-calibration-design.md
Inline implementation; one final independent review. Defaults and factors preserved.

- [x] RED/GREEN BiasLayout: RW, common3, heading1, physical bounds and prior Jacobians.
- [x] Integrate layout into raw solver and replay covariance diagnostics; regression tests.
- [x] RED/GREEN temporal diagnostic: prior-whitened information, shared visual drift,
      accumulated prefixes, gain conditioning, no false certainty for unobservability.
- [x] Run synthetic stress cases and all8 M3ED windows with fixed shared controls;
      evaluate GT only after completed estimation, include failures/paired coverage.
- [x] Independent review, relevant CPU suite, report/PDF, sources and provenance archive.

Scientific controls: same saved inputs, tracks, visual/depth/gyro noise and budgets;
compare on common qualified timestamps plus wider pairwise support. No surface
variants, no GT-driven noise tuning, no full-route or production VIO claim.

Ruling: gain selection remains a report-level conditional ablation and is not wired
into replay readiness; full gain uncertainty must not be silently discarded there.
Review: no Critical/Important findings;107 CPU tests, default RW numerical parity
within1e-9,100 oblique-axis bound checks and direct Gaussian comparison verified.
