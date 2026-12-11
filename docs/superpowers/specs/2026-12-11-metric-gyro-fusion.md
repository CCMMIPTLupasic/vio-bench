# Metric visual uncertainty + physical gyro dynamics CPU prototype

User approved combining MAC-VO-style visual uncertainty with LBDU-style gyro
dynamics. Continue in existing isolated worktree; CPU saved data only, <=2 threads.
No GPU/inference/training, paid APIs, surface-change experiments or default changes.
This is a research implementation of the mechanisms, not reproduction of learned
MAC-VO/LBDU weights or a claim that the current CT3 confidence is calibrated.

Common optimized state: camera poses, world landmarks, body-frame 3D gyro bias,
optional angular gain. First pose fixed; seed is initialization, not a sensor factor.
No accelerometer/velocity model in this prototype.

Visual opt-in metric3d factors backproject [u,v,rho] and propagate its covariance
with the Jacobian, retaining cross axes and optional supplied depth gradient.
Use each measurement once. Points with missing depth stay in the graph with pixel
factors; large relative rho sigma uses the original pixel/depth factor. Shared
world landmarks retain source uncertainty. No surface association module added.

Gyro opt-in so3 factors use Log(DeltaR(b)^T Rbi^T Rbj), declared camera/body
extrinsics, full 3D measurement covariance propagated through raw gyro samples.
Bias is interpolated between camera nodes; both endpoint bias columns enter
the factor. Noise covariance excludes bias-state uncertainty to avoid counting
it twice. Support optional raw per-sample continuous measurement Q with explicit
scope/provenance; nominal density remains an explicit fallback.

Bias controls: existing constant/RW/heading; new smooth GP (initial bias, initial
bias rate, integrated rate random walk plus original bias diffusion) and optional
exported affine dynamics db/dt=A*b+c with process density Q. Discretize affine
transitions with matrix exponential/Van Loan, whiten their conditional process
residuals. Exported transitions are a future learned-model interface, not trained
predictions. Require complete SPD fields/provenance/availability; reject unavailable
predictions on prefixes. No GT or recycled posterior enters this contract.

Validation: geometric Jacobian/whitening equivalence, physical scaling, missing
depth, nonidentity extrinsics, full-axis bias recovery under excitation, smooth
prior covariance, affine transition analytic cases and causal prefix rejection.
Synthetic known uncertainty is labeled as such. Score frozen M3ED windows on the
same GT support in a separate process, preserving solver failures and source visual
baseline. APE remains local-window SE3 scale1, not full-route success.

Reference: MAC-VO arXiv2409.09479v2; LBDU-VIO arXiv2609.39125v1. Adaptation uses
linearized inverse-depth covariance rather than MAC-VO's exact depth-product
moments, and affine transitions/smooth priors rather than trained neural ODEs.
