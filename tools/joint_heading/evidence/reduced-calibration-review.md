# Reduced calibration review — 2026-12-10

Separate-context read-only reviewer: review_reduced_calibration.
No Critical or Important findings under the experimental specification.

Verified basis mappings, body-coordinate physical bounds, prior Jacobians,
structural sparsity, full covariance projection, conditional gain information,
prior-whitened temporal gating and shared visual-drift confounding.
Report-level fixed-gain selection remains separate from replay readiness.

Reviewer ran24 scoped CPU tests, compared default RW behavior directly to HEAD,
and checked100 oblique heading axes with nonzero bias priors. Pose/bias/gain
deltas were at most6.6e-10, covariance differences at most8.8e-10. Mapped RW
node covariance was exact. Temporal Gaussian posterior matched a direct solve
within1.6e-17 in mean and8.2e-19 in covariance; zero-quality input preserved priors.

Builder verification:107 relevant CPU tests also passed from an independent
source copy; all72 real local APE values agree with evo within2e-14m. No GPU,
model inference or network activity in review. No full-route improvement claimed.
