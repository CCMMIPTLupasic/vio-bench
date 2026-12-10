# CoTracker3 confidence for target-depth admission

This opt-in experiment preserves CT3's separate per-point, per-frame confidence
and uses it to reject unreliable target-depth observations. The first policy
gates only tracks **without positive birth-depth weight**. Initial depth,
coordinates, visibility and visual-factor weights stay unchanged. `all` is an
explicit broader ablation. The default gate is off.

The confidence head classifies tracking error within 12 pixels in the pinned
[CoTracker3 training implementation](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/models/core/cotracker/losses.py).
It is **not** calibrated pixel variance, correct-surface probability, or scene
staticness. A high score can still associate depth with the wrong surface.
The nominal threshold 0.9 is an unvalidated research setting, not a result.

## Prepare a runtime

The published baseline tree does not contain the complete late SP+CT3 runtime.
Prepare an isolated copy of the qualified runtime used for your run:

```bash
python tools/track_confidence/prepare.py \
  --source /path/to/qualified-project/methods/leapvo \
  --out /path/to/new-confidence-runtime
```

The preparer checks exact source anchors, compiles changed modules and refuses
existing outputs. It copies Python modules, never datasets, models or weights.
`confidence_preparation.json` records source/output hashes. The runner retains
the original project helper root (`landmarks.flowcache` and dependencies);
override with `--project-root` if needed. That root, LEAP-VO, CT3 and their normal
dependencies must remain available. This directory is not a self-contained
distribution. Missing or ambiguous integration anchors fail explicitly; matching
anchors do not certify every change elsewhere in another runtime revision.
Frozen original sources in `fixtures/` are test inputs only.

## Matched control and candidate

Append these options to an otherwise unchanged qualified SP+CT3 command:

| Variant | Additional options |
| --- | --- |
| Record-only control | `--record-track-confidence --save-front-cache` |
| Candidate | `--track-depth-confidence-min 0.9 --track-depth-confidence-scope missing-birth` |
| Soft weight | `--track-depth-confidence-mode soft --track-depth-confidence-power 1` |
| Broader ablation | `--track-depth-confidence-min 0.9 --track-depth-confidence-scope all` |

Both require `--tracker cotracker3 --track-filter common`. Depth gating additionally
requires `--depth-source registered --rgbd-depth-observations tracked`.
Image-coordinate refinement is rejected until its confidence association is
qualified. `--record-track-confidence` alone does not write disk caches:
use the existing `--save-front-cache` option for that.

In soft mode the **final robust depth precision** is multiplied by
`confidence ** power` (positive, configurable; default 1). Residuals, Jacobians,
the original depth precision cap and Huber normalization are preserved. A minimum
threshold can optionally be combined with soft weighting; omitted minimum means
0. Confidence 0 gives zero factor weight. The scope remains `missing-birth`
unless explicitly changed to `all`. Missing/invalid/pixel-mismatched confidence
still rejects eligible observations; unqueried birth-depth observations retain
their original precision. `comparison-policies.json` defines the record-only
control, soft linear candidate and four thresholds .3/.5/.7/.9. All reuse one
confidence-bearing measurement cache, with separate output directories and the
same frame/query/depth configuration. These are presets, not measured winners.

For native BA replay, retain the same dataset, frame range, seeds, depth settings
and source queries. Both variants read the **new** track cache:

```text
control:   --tracker cached --track-filter common --record-track-confidence
candidate: --tracker cached --track-filter common --track-depth-confidence-min 0.9
both:      --points-in CONTROL/query_points --cache-in CONTROL/track_cache
```

Add the same registered/tracked-depth options and normal required runner options
to both commands. These are command suffixes, not independent full commands.
Native BA still requires the runtime's usual dependencies/hardware; this change
does not convert the full backend to CPU.

Only track-cache identity gains the confidence schema; query-cache identity is
unchanged. Old visibility-only caches are incompatible when confidence is requested.
The adapter never fabricates confidence from binary visibility. Missing, invalid,
out-of-range or coordinate-mismatched scores reject eligible depth rows. Scores
are associated with the exact point ID, target frame and measured pixel. The
latest 128 target frames are retained; older eligible observations fail closed.
Backward tracking follows the original predictor's time reversal, support queries
are trimmed, and raw query-time scores are preserved. The original backend
excludes source==target depth rows. CT3's existing window/lookahead behavior is
inherited; this is not a new end-to-end causality guarantee.

## Verification and remaining experiment

```bash
python -m pytest -q tools/track_confidence
```

Tests execute the patched saved frontend and actual `TrackedDepth.rows` on CPU,
including cache roundtrip, padded queries, backward score mapping, exceptions,
depth gating and exact unchanged default-off outputs. Fake model outputs test
the capture boundary; they do not establish native CT3 compatibility or accuracy.

No new GPU/model job was launched for this change. The inspected original adapter
saved only queries/tracks/visibility, so its existing caches cannot evaluate this
policy. APE improvement remains **unmeasured**. Once confidence-bearing measurements
are available, compare control/candidate on matched windows across M3ED, ROVER,
Rosario, TerraSentia and FoMo (including winter), reporting common GT support,
coverage, rejected-depth counts and APE. Do not select thresholds on test GT.

`frontend_stats.track_confidence` reports repeated BA row events, not unique tracks;
`tracked_depth.latest['tracker_confidence']` carries per-row raw scores when gated.
