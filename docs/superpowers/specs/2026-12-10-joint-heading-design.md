# Joint visual / gyro-heading experiment

Approved basis: the user's request to implement the model discussed in the four-page refinement and article-idea slides. This is run preparation; no GPU access, CUDA, paid compute or new model inference is authorized.

## Deliverable

A CPU reference optimizer over raw saved image/depth observations, shared camera poses and world points, time-varying three-axis gyro bias and an optional constant scalar gyro gain error. A bounded prefix replay implements the configurable seven-second visual-output/shadow-calibration stage. Native SP+CT3 captures can be converted without changing their queries or caches; future GPU work is only cache acquisition. This does not replace the compiled LEAP backend or claim production online VIO.

The reference recomputes each bounded prefix from the same original priors. Previous posteriors may initialize but must not be added as independent priors. This keeps all cross-correlations without pretending to implement fixed-lag marginalization. It is intentionally bounded; a full-route production marginalizer is outside this reference. Original caches/seeds can have future context and must be labeled; past-only factor admission alone is not end-to-end causality.

## Model

- Camera-to-world poses and world points are shared by all factors. The first pose fixes gauge. No accelerometer, velocities, gravity dynamics or GT enters estimation.
- A point without measured birth depth remains a bearing observation. Initialize by triangulation where possible, otherwise by a nominal starting depth with no fabricated measurement. Nonobservable scale/covariance must remain explicit.
- Pixel covariance may be supplied, or derived by an explicit configurable nominal covariance times `1 / confidence**power`. CT3 confidence is not called calibrated variance. Missing target scores fail in required mode; nominal fallback is explicit and reported. Source detector observations have their own nominal uncertainty.
- Valid raw inverse depths enter once at their observed pixels with measured precision. Optional smooth inverse-depth gradients give the conditional residual `r_rho - gradient @ r_uv`. Ambiguous-surface flags remove only depth, retaining 2D. No implicit completion or synthetic confidence is allowed. Multimodal association is a later extension, not silently approximated by a perfect depth.
- Gyro integration is full SO(3), with `(omega-b)/(1+kappa)`. It uses declared camera/IMU extrinsics, time offset and max-gap policy. The factor constrains only projected forward heading, not all attitude axes. All three bias components are represented but priors retain unobservable directions.
- Bias nodes have random-walk priors with variance `walk**2 * dt`; gain is one constant with its own prior. Fixed / bias / bias+gain are separate variants. A second free angle-drift state is not introduced.
- Gyro factors use nominal sensor noise. Do not inflate them again by calibration posterior covariance while the same calibration states remain latent: that double-counts uncertainty. Marginal pose/bias covariance comes from the joint undamped local information, with rank checks. Unit-sum inverse-variance heading weights are diagnostics under an independence approximation, not an extra blend of correlated posterior trajectories.
- During warmup, published poses come from the visual solve; gyro is read and a shadow joint solve estimates calibration. Movement detection uses visual displacement/rotation with support; seven seconds starts at detected motion. Timer alone does not certify observability. Weak geometry, singular curvature, bounds or failed convergence prevent declaring a calibrated winner.

## Packet boundary

NPZ arrays (no pickle): `timestamps_s[F]`, `intrinsics[3,3]`, `seed_Twc[F,4,4]`, `obs_frame[M]`, `point_ids[M]`, `uv[M,2]`, `rho[M]`, `rho_precision[M]`, `is_query[M]`, `available_after_s[M]`, `confidence[M]`, optional `pixel_covariance[M,2,2]`, `depth_gradient[M,2]`, `depth_ambiguous[M]`, plus `gyro_timestamps_s[L]`, `gyro_omega_rad_s[L,3]`. JSON metadata records schema, camera/body frame, confidence provenance, seed/context limitations and source hashes. Each physical point/frame occurs once; conflicting same-availability duplicates fail. Source IDs remain stable. Invalid depth has zero precision. GT/evaluation arrays are never used by conversion/estimation.

## Configuration and runtime

Versioned JSON, strict unknown-key and numeric validation. Explicit sensor calibration and noise; configurable warmup, confidence power/threshold, bias/gain priors and bounds, motion/readiness gates, optimization budget and maximum frames/points. New outputs only; immutable input hashes, command/config/software receipts and JSONL diagnostics. No torch or ClearML import in CPU replay or plan mode.

## Validation and release

Meaningful RED/GREEN tests cover: exact depth/pixel covariance coupling, no-depth support, source uncertainty, bad confidence, bias/gain observability, full 3D integration under tilt, wrap and dropout, warmup boundaries, prefix factor admission, no posterior double counting, weak geometry, malformed/unknown inputs and actual CLI output. Synthetic bounded replay must cross seven seconds. Existing M3ED saved windows give an explicitly nominal-confidence compatibility smoke; no APE winner can be inferred from it. Future native exports preserve exact calibration, pose-frame, IDs and availability, and shared-GT APE is a separate evaluation job.

Existing default behavior remains unchanged. Deliver code, operator commands, a sources archive and evidence. Do not claim CUDA compatibility, full-route accuracy or physical calibration from these CPU checks.
