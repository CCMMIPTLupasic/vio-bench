# Night CPU research: latent angular fusion

User explicitly requests overnight research toward combining visual and inertial
errors. GPU remains unavailable; use local saved data and CPU, max2 threads.
Surface-change hypotheses remain deferred. No paid API, neural inference, external
messages, deployment or new background agent. No automation create tool is exposed;
prepare and launch a bounded independent CPU batch, not a promised agent wakeup.

Approach selected: joint latent-heading MAP with explicit gyro bias and shared
visual angular drift, replacing noisy-regressor calibration as the main diagnostic.
Keep existing raw BA/defaults unchanged. This is heading-level fusion/replay,
not full accel+velocity VIO, and not a new native frontend/BA.

State: headings psi (first fixed), slow block gyro biases b, optional block visual
drift rates d, and optional constant angular gain kappa. Visual observations may
be heading increments or absolute relative heading, explicitly declared. Absolute
mode avoids pretending differences of noisy poses are independent. Shared drift
is integrated over blocks. Gyro factor: g=(1+kappa)*diff(psi)+b*dt+noise.
Both measurement channels have supplied noise/quality; priors on b/d use correctly
time-scaled random walks. Gain bounded, with a proper prior. No free variance
minimization or normalized sensor weights replacing absolute uncertainty.

At fixed gain the model is linear Gaussian; solve sparse normal equations with
column scaling and no added damping. Profile gain by bounded1D optimization.
Optional Student-t likelihood on both sensor channels via IRLS; proper costs and
original priors preserved. Joint local covariance includes calibration/drift states
and gain cross terms. No unjustified certainty when common drift and bias confound.
Point estimates outside declared physical bias bounds remain explicitly unqualified.

Real study: saved M3ED visual body poses converted by declared T_imu_cam. Estimate
initial gyro bias only from existing stationary0..4s prior, no GT. Gyro-only SO3
propagation and heading-level fusion are recorded-stream hypotheses. Heading-only
translation replay rotates saved visual steps and preserves their metric lengths.
Raw residual-depth scale is not claimed fixed. Full-route versus local-window
results must never be merged. Source visual/caches may contain future context;
full-route optimization is offline, not online output.

GT is exported/scored by a separate process from raw GT using declared
T_prophesee_imu @ T_imu_rect. This reproduces all8 evaluation-only windows within
2e-5m and2e-9 rotation entries without parameter fitting. Score camera-frame
position APE SE3 scale1 on common timestamps, relative heading/rotation and first-
pose-aligned direction. No GT parameter selection; report complete sensitivity grid.

Night batch: fixed seeds, cases with gyro-only error, visual-only drift, both,
independent outliers, gain and changing biases. Include covariance coverage and
bad/no-quality cases, not only RMSE. Bounded maximum6h CPU wall, sequential jobs,
atomic progress/results, exact source snapshot, PID/log and completion receipt.
No claim it continues if machine/app terminates. No automatic morning message.
