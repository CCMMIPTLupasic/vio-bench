# SGBM depth: disparity uncertainty in the registered-depth path

The 16 November four-dataset runs exported SGBM optical Z but used the sensor RGB-D assumed sigmaZ=.03+.02Z. They also changed edge masks and recomputed the frontend: their regression is not an isolated temporal-factor ablation. The frozen server code and completed results remain unchanged.

For Z=fB/d and rho=d/fB, a constant disparity sigma gives sigma_rho=sigma_d/(fB). The inverse-Z precision is (fB/sigma_d)^2, independent of distance. This matches the legacy stereo weighting. sigma_d=.5px remains an assumption, not a fitted or calibrated SGBM confidence. It does not model disparity bias, surface identity, temporal correlation or per-pixel ambiguity.

The registered-depth reader now supports explicit `--depth-noise-model disparity --depth-sigma-disp-px .5`. It requires manifest.source.sgbm and source.fb to agree with the hashed intrinsics fx*baseline_m. Missing, nonfinite, negative or mismatched fB fails closed. The depth maps are unchanged. Birth priors and tracked target-depth factors use the same reader precision, including the existing cap and Huber weighting. No pixels are filled, and the existing edge/visibility/deduplication gates are unchanged.

The default `linear` model and its cache identity stay unchanged for recorded RGB-D, including TerraSentia. Disparity model, fB and sigma_d are included in the new reader/cache identity and run_stats/preflight; a linear-weight cache cannot silently stand for this configuration.

The benchmark launcher accepts plan.depth_noise_model="disparity" and plan.depth_sigma_disp_px=.5. Old plans still default to linear. A controlled new run must have a separate output directory and should hold source tracks, gates and other settings fixed; changing only this weight model in a fresh full frontend run still does not isolate all sources of variability.

CPU verification: 42 checks passed using /private/tmp/vio-track-depth-venv/bin/python, modules test_disparity_noise, test_registered_depth, test_temporal_depth, test_rgbd_inputs, test_rgbd_hooks and test_soft_scale_torch. New checks independently perturb known disparity at several distances and obtain a one-sigma normalized inverse-Z residual, verify sampling/precision cap/missing data, calibration/provenance rejection, cache separation and actual CLI preflight. No GPU, new VO or measured accuracy gain.
