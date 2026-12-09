# Second CPU research prototype, registered before experiment runs

Authorization: user asks to develop and test the three refined ideas. Saved
data and CPU only remain the binding constraint. No GPU, paid service, new
neural inference, production implementation, push or publication.

## Inherited model and controls

Frozen baseline.py and hashed inputs copied from the preceding study. Same
camera pose/inverse-depth window model, optimizer and source-camera gauge.
Pixel sigma1.5px, bias sigma.003rad/s, density.000558220, rotation floor.0003rad.
Always retain fixed bias, free bias and previous history-weight controls.
Up to96 training points; id%5==0 excluded from local fitting. GT used only
after method decisions. Same source stereo calibration already in packet.

## H1: coordinate/depth coupling

Compare scalar-independent factors, marginal depth variance inflation, full
joint coordinate/depth whitening, depth-only rejection on detected ambiguity,
and the combined variant. On a locally smooth depth field g=d(rho)/d(u,v),
the covariance has pixel/depth cross terms; conditional depth residual is
r_rho-g*r_uv. Ambiguous depth surfaces use depth-only rejection, retaining
the image factor. No new geometric truth is supplied to real fits.
Only target-coordinate/depth coupling is changed: source image rays remain
conditioned exact as in the baseline. Synthetic source pixels are exact by
construction. This is not a full propagation of source-bearing uncertainty.

Native dense depth patches are absent. Real M3ED g is only a sparse proxy:
local weighted plane fit to OTHER training depth observations in same frame,
radius64px, >=5neighbors, acceptable planar conditioning. Invalid support
leaves the baseline noise unchanged. Report coverage; never claim native
surface-boundary verification. Synthetic dense sensor renderer supplies
actual local slope and boundary observations independently of fitted poses.
Synthetic gradients/ambiguity come from the noiseless rendered depth field,
while scalar sampled depths have noise. This is an optimistic oracle-patch
mechanism control, not a practical gradient estimator on noisy depth images.

## H2: candidate verification on subsequent measurements

For each real12-frame window fit first6frames. Freeze candidate bias. Predict
next3frames for validation, last3 for untouched testing. Common fixed-bias
prefix state/velocity initializes both predictions; only proposed bias differs.
Validation uses locally withheld tracks born before prefix end. Require >=8
validation observations, same support, nominal Student-t predictive score
improvement >.05nats/observation plus a parameter-count penalty.
No refitting on validation/test measurements. Keep always-old and always-new
controls, acceptance rate and test scores. Also evaluate next rotation against
GT after decisions. This is solver-level temporal separation, NOT genuine
end-to-end causality: cached tracks and original seed may contain later data.

## H3: competing explanations

Fit four separate prefix models, never all corrections simultaneously:
no new calibration, 3D bias correction, one clock offset, one additive disparity
offset. Bias prior inherited; time sigma.01s and bounds+/-.03s; disparity
sigma.5px and bounds+/-2px. Clock uses local preintegration derivative, checked
against exact shifted integration. Disparity affects BOTH source and target
inverse-depth measurements by offset/fb. Candidate models predict from their
own fitted prefix geometry (whole-model comparison, not isolated parameter
causality). Score next3frames, select with fixed complexity penalty or report
ambiguous if advantage is insufficient; untouched last3frames are evaluation.
Implementation audit amendment: if two leading penalized predictive scores
are within the already declared .05nats/observation margin, label competing
explanations ambiguous and retain fixed. A win over fixed alone is insufficient
to identify one explanation. No threshold was selected by GT outcomes.
Positive clock offsets are offline recorded-clock hypotheses and may require
buffering online. No live/past-only deployment claim.

## Synthetic controls

Fixed random seeds, clean/sloped/edge depth fields with coordinate jitter;
true bias changes, true clock offset, true disparity offset, transient visual
fault and persistent coherent visual fault. Known generation parameters only
score correctness; estimator sees synthetic sensor measurements and fixed
priors. Demonstrate limits as well as recoveries; no threshold tuning by GT.

## Outputs and limits

Per-window/case rows, all solver failures, parameter bounds, sparse-gradient
coverage, paired controls, withheld validation/test scores and GT diagnostics.
Prediction scores account for measured source-depth variance and target noise;
they omit full pose/model uncertainty and are not calibrated probabilities.
No trajectory APE, physical gyro-bias truth or transfer/generalization claim.
The main comparison is conditional on the declared nominal noise model.
Four CPU threads, max90 evaluations per fit; any sensitivity cap extension
retained separately. Review numerical correctness before interpreting outcomes.

## Support audit: additional fresh-query diagnostic

Primary temporal checks retain only held-out tracks born before prefix end.
Audit found only2test observations/2tracks in w301 and3/1track in w501; their
score gains are therefore insufficient evidence of an improvement. Additional
diagnostic admits held-out query ids born after prefix into future scoring
only after their source frame becomes available. The calibration proposal and
validation/test time split remain frozen. No future query enters prefix fit.
Report these results separately, without replacing the original protocol.
