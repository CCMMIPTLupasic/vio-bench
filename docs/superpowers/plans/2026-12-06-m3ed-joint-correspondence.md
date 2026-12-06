# M3ED joint correspondence gate implementation plan

**Goal:** Offer a causal, testable common rejection path for visual and depth
associations, with unchanged controls and explicit evidence limits.

**Spec:** `docs/superpowers/specs/2026-12-06-m3ed-joint-correspondence-design.md`.

**Interfaces:** `NativeLK.filter_visual_weights(weights, ii, jj, kk, targets)`
returns a fresh tensor; `gate_visual_ba(source)` inserts its call before visual
BA weighting; the generator enables that insertion only with native LK input
and the explicit visual-gate flag.

## Task 1: Common visual gate

- [x] Add failing real-HDF5 tests for accepted/rejected/padded rows, tiny positive
  weights, nonfinite inputs, immutable inputs and future-frame rejection.
- [x] Implement the gate using the existing LK consistency test and separate
  visual counters. Run the new and existing LK tests.

## Task 2: Runner integration

- [x] Add a failing executable generated-BA boundary test proving the raw audit
  tensor is preserved and the solver receives only gated weights.
- [x] Add the opt-in flag and fail closed for absent/ambiguous BA hooks.
- [x] Exercise the same hook against the saved executed M3ED BA factory on CPU.

## Task 3: Evidence and delivery

- [x] Freeze a CPU-only replay protocol before running new comparisons. Compare
  unchanged control against common rejection on all eight saved windows;
  report direction, positional error, retained observations and failed windows.
- [x] Run the appropriate suite and attempt the project suite, reporting missing
  external runtime dependencies rather than silently skipping them.
- [x] Request one independent code review, address material findings, write the
  reproducible report and leave the patch in its isolated branch for review.

## Review focus

Reject inactive and nonfinite rows without NaN propagation; keep partial-axis
weights for accepted matches; preserve causality and caller ownership; run the
hook before kernel/depth processing; preserve old runners when the flag is off.

## Ledger

Baseline heading tests: 4 passed on 6 December. Git origin fetched on bibaboba;
latest experimental code is 2b11bb7. Earlier 6 December diagnostics are reused,
not rerun. Worktree is separate from the author's clean source checkout.


Final ledger, 2026-12-06: RED 7 failed / 4 passed for initial behavior;
runner/closure integration RED 2 failed / 10 passed; independent-review NaN
regression RED 1 failed / 8 passed. Final focused suite: 25 passed. Actual
saved BA factory weight-flow/NaN boundary passed on CPU. Full project pytest
attempt has three collection errors due to missing external temporal_depth,
rgbd_inputs, and matplotlib. No full-suite or GPU success is claimed.

Eight-window frozen proxy replay complete with all arms, zero disconnected
windows. Separate non-BLAS validation agrees within 2.85e-14m. Independent
read-only reviewer found one production issue (0*NaN), fixed and tested, and
one evidence wording issue, corrected with a preserved provenance receipt.
The report and diagnostic bundle record the GT-initialized upstream proxy
states and lossy8.33Hz endpoint limitation. Full-route GPU validation remains
outside the current grant and is NOT marked complete by this plan.
