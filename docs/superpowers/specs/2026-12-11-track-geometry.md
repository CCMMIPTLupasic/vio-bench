# Track reliability: held-out multi-view and gyro epipolar CPU research

User prioritizes multi-view geometry and gyro guidance; image evidence is optional
ablation. GPU access not granted. CPU saved inputs, max2 threads, no inference,
training, GPU host calls or paid APIs. Surface-change work remains deferred.

Two scores with no GT input:
1. Split landmark IDs by deterministic spatial query cells. Refit visual poses
   using other folds only, keeping native seed as initialization. Triangulate each
   held-out point from strictly earlier observations; current target excluded.
   Predict current UV. Propagate both past-pixel noise and full correlated pose
   covariance (right-local chart) through the conditional landmark fit. Covariance
   is nominal/frozen-IRLS GN, not calibrated posterior. Cached frontend/seed can
   share full-window context; claim residual exclusion, not statistical independence.
2. Relative gyro rotation with measurement plus independent bias/gain prior
   uncertainty. Estimate translation direction on OTHER points for each source /
   target pair. Robust fit with uncertain common rotation; marginalize the joint
   translation/rotation parameters when scoring held-out epipolar residuals.
   Missing parallax, rank or support => unavailable score, unchanged measurement.

Scores are configurable Student-t precision multipliers, not CT3 probabilities.
Combine by min, not product: deliberately a policy, no independence assumption.
Never change source query or raw UV. Apply target precision multipliers once to
pixel information and inverse-depth information; preserve raw CT3 confidence.
Record exact packet content hash, raw UV, IDs, score availability at window end.
No future score may be applied to an earlier native prediction or another cache.

Deliverables: tested reusable CPU geometry modules, offline scoring/reweighting
driver, synthetic and saved M3ED comparisons with separate GT evaluator, proposed
GPU-side matrix with fail-closed input checks. Image audit reuses existing
track_coordinate and is off unless images and a qualified association are supplied.
Do not present CPU reference BA as a native CUDA integration or runtime result.

GPU handoff must provide concrete commands for export -> CPU score -> weighted
CPU replay and clearly identify native adapter qualification as a separate step
requiring the actual granted runtime. No fabricated native BA flag. Trials:
baseline, multi-view only, gyro only, combined; optional image audit separately.
Plan cross-dataset capture for M3ED/FoMo/Rosario/TerraSentia/ROVER; no transfer
success claim without actual data.
