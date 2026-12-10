# Reduced calibration CPU experiments

Authorization: user asks to try the proposed ideas and explicitly defers surface changes.
Use saved data and CPU only. Existing linked worktree is reused. No GPU/inference.

Approaches considered: continue36-bias RW state per short window; reduce to shared
3D or scalar initial-body-up bias; diagnose long calibration memory separately.
Selected by agent: opt-in reduced raw-factor models plus a bounded scalar temporal
calibration diagnostic. Preserve the existing default and identical visual factors.

Raw BA: Config.bias_model=random_walk(default)|constant|heading. Common models use
one bias correction shared by all frames; heading is one scalar along the initial
body-up axis derived from calibrated up and first seed body attitude. Prior mean
and physical bounds remain in body coordinates. Full gyro integration unchanged.
Covariance/diagnostic mappings must support all parameterizations.

Compare constant3, heading1, heading1+gain and data-gated gain on all eight frozen
M3ED windows, alongside the prior recorded controls. Gate uses conditional data-only
Fisher information for gain, normalized by its prior. Rejected gain is a conditional
fixed-gain ablation, NOT a fully marginalized uncertainty estimate. Never feed that
conditional covariance into automatic gyro readiness as a calibrated posterior.
No parameters or window subsets selected by GT. GT scoring separate, scale1.

Temporal diagnostic: scalar integrated gyro minus visual heading regression for
bias and optional gain, with accumulated data information and parameter priors.
An optional nuisance visual angular drift carries shared uncertainty across all
samples; it exposes confounding instead of claiming to identify the faulty sensor.
Recompute each prefix from original priors (no posterior reuse). Information gates
may retain only informed prior-whitened modes, preserving prior uncertainty in
unselected modes. Report gain-specific conditional information and ambiguity.
Synthetic supplied visual quality/confidence is an experimental input, not a
calibrated CT3 score. No raw CT3 confidence exists in the actual M3ED windows.

Test straight/constant-turn/varying-turn excitation, weak/strong priors, deliberate
coherent visual drift, independent low-quality observations and7s versus data gates.
Long memory is only synthetic: disjoint real windows cannot be joined into a route.
Results must report both benefits and failures, covariance scope and convergence.
