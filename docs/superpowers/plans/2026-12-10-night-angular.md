# Latent angular fusion CPU research plan

Spec: docs/superpowers/specs/2026-12-10-night-angular-design.md
Inline implementation in existing linked worktree, final independent review.

- [x] RED/GREEN sparse latent-heading problem: measurement modes, b/d priors,
      bounds/status, known/noisy measurements, gain errors-in-variables recovery.
- [x] Joint covariance and robust cost checks; preserve b/visual drift ambiguity.
- [x] Export method-only full M3ED streams from visual.tum/imu.csv/sidecar. Separate
      GT export and verification against frozen windows; no estimator GT reads.
- [x] Pilot synthetic and fixed real sensitivity grid, independent metric checks.
- [x] Build resumable bounded night CPU worker; smoke/time limit/manifest tests.
- [ ] Review, source snapshot, start real worker and verify PID/progress; report
      what is actually running, with paths and no unsupported future promises.
