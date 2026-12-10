# CT3 confidence depth admission implementation plan

Execute inline with executing-plans; request independent review at completion.

Goal: preserve CoTracker3 per-observation confidence and use it to admit target
depth for points without birth depth. User approved using this signal; the first
comparison keeps coordinates, visual weights and initial depth unchanged.

Architecture: opt-in preparation of an isolated existing runtime, following the
project's generator pattern. Do not copy an incomplete late runtime into main.
Patch its actual frontends.py / temporal_depth.py / leap_stereo.py with verified
anchors; provide the new confidence module beside them. Default remains off.
No GPU execution, no model inference, no GT-based parameter tuning.

Files: tools/track_confidence/confidence_depth.py (capture + association bank),
prepare.py (strict isolated runtime preparation), test_confidence_depth.py
(API/numeric/cache checks), test_source_integration.py (real snapshot execution),
README.md and example-policy.json (nominal research setting, not calibrated).

- [x] Write failing tests: raw forward capture including backward pass/support
  queries, query override, cleanup after failure; no probability fabrication.
- [x] Test finite scores, missing/stale/coordinate-mismatched confidence, padded
  slots, retained birth depth and exact visual-weight preservation.
- [x] Implement bounded per-(point,target frame) bank; cached values travel with
  exact raw coordinates. Do not turn the coarse12px classifier into a variance.
- [x] Integrate recording, schema-qualified track caches and explicit CLI opt-in.
  Existing query caches retain identity. Old visibility-only cache fails when on.
- [x] Execute patched frontends and real TrackedDepth.rows on CPU. Exercise the
  preparation CLI against the saved qualified runtime; preserve source hashes.
- [x] Inspect saved cache writer: old format lacks raw confidence; no usable local raw-score cache;
  do not infer it from binary visibility or claim an unperformed APE result.
- [x] Review and document; publish a feature branch with the matched control/candidate
  commands and remaining native-run requirement. No change to canonical baseline.

Review focus: raw model.forward may be invoked directly (hooks are insufficient);
backward timestamps and support-grid trimming; confidence tied to the same pixel;
invalid/missing confidence fails closed only for eligible depth; finite memory;
cache schema incompatibility must be explicit, not silently mapped to confidence1.

Verification: 14 CPU tests passed; prepared actual CLI help/invalid-policy and RGB-D normalization checked. Independent review passed after fixing validation order. Pinned upstream predictor exercised with a fake model core; no neural inference. Native APE remains unmeasured.
