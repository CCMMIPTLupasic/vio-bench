# Five-recording CPU transfer study — 2026-12-09

User asks to continue toward progress across datasets, not M3ED alone.
Binding constraint: saved data and CPU only, no GPU access/new inference.
This is a research output-replay prototype, not a native BA implementation.

## Data

Five recordings: ROVER Park, ROVER Garden, Rosario03, TerraSentia four_rows,
M3ED tree_tunnel. Both all-depth and late-depth full saved runs are included;
no per-record selection between these backbones. Each has identical-time
as-emitted visual and gyro-heading streams. Input SHA256 manifest retained.
Five recordings across four dataset families (Park and Garden are both ROVER).
One record per named scene, n1; equal-record summaries weight ROVER twice.
All recordings were seen in previous studies:
this is exploratory retrospective transfer, not prospective confirmation.

## Qualification

Reproduce the original heading trajectory from midpoint-relative visual body
increments and saved heading orientations. For Terra, convert camera outputs
to body using recorded static TF, then convert corrected body poses back.
No GT-dependent state initialization/alignment is used by replay.
Orientation difference heading-versus-visual is a rotation about a fixed world
axis; infer that axis from the first observed nontrivial difference, then
verify the contract. Do not infer it from future poses or ground truth.

## Fixed heading policies (same for every record/backbone)

- heading: original gyro-heading.
- visual: original visual pose control (reorientation must reproduce it).
- blend25: correct25% of current visual-minus-heading angle.
- complement10: exponential correction toward PREVIOUS visual-minus-heading
  angle, time constant10s, correction-rate limit0.1deg/s.
- complement10_uncapped: same10s, no rate cap.
- complement2 / complement30: declared sensitivity controls, same rate cap.

Updates change only future emitted relative increments. Full-route end-of-run
visual fits, GT, score or dataset identity never choose a correction policy.
The heading correction is an effective angular-drift compensator; it does
not identify physical sensor bias. Its visual reference can itself drift.

## Scale policies

Use the same frozen metric stereo-chord measurements for every heading
policy of a backbone. End plus measured CPU cost (or actual logged delivery)
defines availability. Reuse the qualified centered-reference replay; wait
for its right neighbor before using a measurement. Gate both metric and own
chord >=0.35m, proposal clipped[.8,1.25].

- none: no scale correction.
- first: existing first accepted stereo proposal, future increments only.
- consensus3: take the last3nonoverlapping completed anchors; require same
  direction of scale deviation, max log-proposal spread<=.03, and median
  magnitude>=log(1.02). Then freeze their median proposal permanently.
  Until admission, identity; no correction of already published history.

These are nominal engineering thresholds, not calibrated confidence levels.
Anchor data are held fixed and are not recomputed after heading correction.
Heading is corrected in body coordinates; scale is then applied to native
output increments (camera-origin for Terra), matching the inherited output
replay and stereo camera-chord source. This is not rigid-body BA feedback.
Alternate body-first scale order on Terra, using the same native-chord gains,
changes APE by at most0.001214m (late); max pose difference0.010343m.
It does not change policy rankings or the transfer conclusions.
M3ED logged anchors inherit earlier same-recording stereo calibration and
accepted-window selection. This is not a new independent scale source.

## Evaluation

7heading x3scale x5records x2backbones =210full-route CPU replays. Same native
matched reference timestamps within each record; verify all/late GT supports
and raw fixed baselines. One global SE3, scale1; legacy fixed marker arm
contract reproduced to <.001m (baseline APE tolerance1e-4m). Never Sim3 for
primary metrics. Park758GT, Garden1040, Rosario980, Terra1773, M3ED1191 expected.
Terra reference is GPSXY with assumed z0 and unverified lever, not 3DGT.

Report every global policy, mean log-ratio and worst regression across records,
not an oracle best policy per dataset. Compare BOTH raw heading and the strong
existing heading+first-scale control. No deployable/global method claim from
post-hoc ranking. Negative transfers remain visible.

## Checks and boundaries

Prefix-invariance under truncation, no application before availability,
These are replay-stage properties conditional on frozen input streams;
end-to-end causality of cached neural frontend is not requalified here.
constant controls recover source streams, correct camera/body lever handling,
fixed SO3 gauge invariance. No GPU runtime claims. Replay duration is CPU
postprocessing only. No raw image/depth BA feedback, rawgyro reintegration,
new association quality estimator or full five-record BA re-evaluation.
