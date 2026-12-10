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
- [x] Review, source snapshot, start real worker and verify PID/progress; report
      what is actually running, with paths and no unsupported future promises.

Completed: code review fixes covered by regressions; 79 CPU tests. Full M3ED
12-variant grid and 16-model bias-stability grid scored separately; all APE
checked against evo. Frozen exports reproduce exactly. Detached batch completed
3000 trials / 21000 model attempts in 885.68 s, supervisor return code 0.
No GPU, inference or paid API calls. See evidence/20261211-angular and report
package reports/vio-angular-night-20261210 under the shared workspace.
