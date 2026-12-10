# RGB-D tracker trials and soft CT3 confidence

User selected SceneTracker and sparse DELTA, retaining the soft-confidence idea.
Execute inline in the existing isolated feature worktree. CPU/saved-data only;
no GPU, paid inference, shared VM edits, or new full dataset downloads.

Design: compare the same RGB-D clip, calibration and source query IDs through
two pinned upstream adapters. Preserve predicted UV/Z and any native visibility
or confidence separately. Missing fields remain missing. SceneTracker lacks a
visibility head; do not silently make all tracks visible. Reject invalid source
depth rather than fill it with invented metric depth. Qualify input holes and
shape/coordinate conventions before attempting model execution. An input/API
smoke is not VIO integration, accuracy or APE evidence.

Alternatives considered: native per-window frontend replacement (later, after
tracker qualification), offline raw measurement export (chosen for first trial),
whole dense-video DELTA (unnecessary for our sparse source points).

For CT3 add explicit threshold/soft modes and positive confidence power. Multiply
the final robust depth precision by c**power, preserving the original residual,
Jacobian, robust threshold and visual weights. Keep default policy off and prior
threshold flag compatible. Presets: record-only, soft c, thresholds .3/.5/.7/.9.
Do not silently enable confidence for unrelated trackers or recalibrate scores.

- [x] Inspect pinned model entry points/checkpoints and available saved RGB-D.
- [x] RED/GREEN tests for soft weighting through actual TrackedDepth.rows,
  threshold combinations, scope and default-off compatibility; version presets.
- [x] RED/GREEN boundary tests for RGB-D inputs, source query identity,
  metric Z, resize/camera conventions and native model output conversion.
- [x] Implement standalone pinned adapters + CPU preflight/run CLI and receipts.
  Attempt a bounded pretrained CPU smoke where dependencies/weights permit.
- [x] Search public VIO applications; record sources and limits of negative search.
- [x] Verify actual CLIs, tests, saved inputs; independent final review and publish.

Review focus: multiplying residual vs precision, double robustification,
confidence missing vs visibility missing, camera-space vs world-space tracks,
depth holes/resizing, third-party import side effects and checkpoint provenance.

Ledger: baseline full pytest fails collection in methods/dbafusion/tests/test_scripts.py
because evo is absent in existing Python environment. Targeted confidence tests
were green before change. This unrelated environment failure must remain reported.

Final evidence: both pretrained CPU models passed at384x512 on10 saved FoMo frames/8 shared queries.25 targeted tests passed; full suite31passed/1pre-existing test_patch_build failure after installing declared evo dependency and using writable Python cache. Independent review passed after fixing DELTA package isolation and nonfluent train(). No native VIO/APE or cross-dataset accuracy result. No GPU.
