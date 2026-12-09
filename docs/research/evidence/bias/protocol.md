# CPU tests of visual/depth/gyro-bias hypotheses

User authorization: test all three hypotheses, saved data and CPU only; no GPU access.
This is an isolated research prototype, not a production VIO implementation.

## Data and separation

Eight frozen M3ED windows, 12 frames each at 8.33 Hz, up to 600 original SP/CT3
queries, source and target stereo inverse depths, raw 400 Hz gyro and saved
as-emitted visual poses. Files and SHA256 are in inputs/manifest.json.
Estimator inputs exclude evaluation-only.npz and the packet's saved rotations.
Initial poses come from the saved visual trajectory, never GT or GT triangulation.
That trajectory may already include the held-out tracks: all held-out scores
are conditional local-refit checks, not independent end-to-end holdout.
GT is read only after each fit for scoring. Full-stream raw arrays contain GT;
the estimator reads only imu.csv. The old MP4 LK proxy is not used.

## Fixed model

Anchored source bearings, one inverse depth per track, free camera poses with
first pose fixing the gauge, one constant 3-axis body gyro bias per window.
Pixel sigma 1.5 px; existing inverse-depth precisions capped at 1e6;
Huber threshold 3 in whitened pixel/target-depth residuals. Source priors
and initial bias prior are Gaussian. Initial bias is raw mean on [0,4) s;
initial bias sigma .003 rad/s, gyro density .000558220 rad/s/sqrt(Hz),
rotation floor .0003 rad (the floor is nominal, not GT-calibrated).
Density provenance: inputs/gyro-startup-calibration.json, maximum empirical
white-noise density from the first4s Allan estimates (.0005582200197).
The .0003 floor is a declared nominal model floor; .003 bias sigma is the
broad prior inherited from the earlier window graph. This mixed diagnostic
noise protocol is not an exact reproduction of the qualified full-route run.
Gyro preintegration uses past left-held samples and a numerical local
bias Jacobian, checked against exact reintegration. No accelerometer.
All variants use the same optimizer, seeds, observations and fixed noise.
Maximum 75 function evaluations, 4 CPU threads, no parameter selection by GT.
Qualification amendment before sweep: tighten ftol from 1e-6 to 1e-8 and
raise the evaluation cap from 45 to 75 because initial termination left high
gradient norms; the same settings apply to every arm. Use non-BLAS sums for
information products to avoid the known NumPy/Accelerate floating-point flags.

Track ids with id % 5 == 0 are held out entirely from image/depth optimization.
They are scored by projection using their measured source depth, which is
also uncertain. Training budgets are spatially stratified and deterministic.
No observation before track birth or after the window endpoint is admitted.
The saved CT3 predictions were made with the original 12-frame context. Prefix
tests truncate the solver measurements, not the original neural inference;
they do not establish end-to-end prefix causality. Stereo calibration is the
one already inherited by this M3ED packet, not independently re-estimated here.

## Tests and predictions

1. History reliability: from a baseline joint fit derive separate per-track
   pixel and target-depth reliability, bounded below at .05; coordinate
   reliability also affects the associated target-depth factor. Refit once.
   Compare held-out pixel prediction and GT relative rotation to baseline.
   This tests residual-based multi-frame reliability, not a complete native
   image/stereo association verifier; coherent outliers may escape.
   Equal-extra-iterations control: refit unmodified baseline from its own
   solution, exactly as the history arm starts there. Depth reliability is
   the product of coordinate and depth terms (minimum .0025, pixel minimum .05).
2. Information/interval: compare 2,3,5,8,12-frame prefixes. Compute local
   gyro-bias information after eliminating pose and inverse-depth nuisance
   variables. Permit bias changes only in directions whose data information
   exceeds the initial-prior information; refit geometry at that fixed bias.
   Report rejected/retained directions and scoring. This is local nominal
   curvature, not calibrated posterior covariance. Sparse windows cannot
   establish continuous marginal-prior propagation over the full route.
   Prefixes also change eligible track births/visibility and composition;
   this is not an isolated intervention on duration alone.
3. Group agreement: fit three interleaved image-tile groups and three deterministic random
   groups of matched size. Compare bias dispersion and held-out predictions.
   Spatial groups are not statistically independent. Check a consensus bias
   (coordinatewise median) by a separate geometry refit.
   Equal track counts do not equalize observation counts, birth/visibility
   histories or depth/information coverage. This diagnoses subset sensitivity,
   not a causal spatial mechanism. Nonconverged group fits make consensus
   inconclusive; they are retained but never used for a consensus update.

## Outputs and limits

Per-window/prefix rows, fit convergence, number of tracks/observations,
held-out raw pixel RMSE/median, GT-relative rotation error, camera displacement
direction/length diagnostics, bias and nominal information. All failures and
unconverged fits retained. No full-route APE, live frontend, generalization,
physical-bias ground truth or online method success is claimed.
Depth-free held-out Sampson errors are also scored, since raw held-out pixel
errors include the uncertain measured source depth. No score determines fit
weights or policy parameters.

## Execution checklist

- [x] Synthetic recovery, noncommuting preintegration, causality and holdout checks.
- [x] Qualified one-window baseline before the complete sweep.
- [x] Run all windows and all three hypotheses, report every result.
- [x] Inspect paired metrics and convergence; independently verify scoring.
- [x] Save scientific plots, HTML/PDF, sources and hashes in one archive.
