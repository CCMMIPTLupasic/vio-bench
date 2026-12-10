# Brief for the GPU-side executor

This task prepared code only. Obtain the user's GPU execution scope/time limits
for your session before running models. Do not treat this file as that grant.

1. Use the supplied archive or this feature commit. Read `README.md` here.
2. Do not modify the active VIO checkout, network services, shared datasets or
   existing native Python environment. Use the new raw-model venv and output root.
3. Bootstrap raw environment; verify the included asset hashes. Configure the
   user's existing ClearML locally. Never print/export credentials.
4. Plan/check `smoke.json`; explicitly execute it only within the new grant.
5. For native confidence runs, copy canonical baseline argv into an args JSON.
   Set native Python/runtime/project paths, ASL, exact noise/IMU options and GT
   frame. Set a small prefix, timeout and memory cap. Inspect `plan.json`.
6. Execute the matrix sequentially with `--resume`. Do not change method design
   or thresholds based on GT. Native control/candidates share measurements.
7. Check capture-vs-cached-control parity and common GT support. Raw RGB-D tracker
   runs are not VIO integration, and geometry_valid is not correspondence accuracy.
8. Return `summary.json`, `summary.csv`, job states/logs, ClearML task links and
   failures. Update KG as draft with actual source/input hashes and run limits.

Known existing full-suite failure: DBA-Fusion `test_patch_build` fixture lacks
`thirdparty/lietorch/lietorch/include/dispatch.h`. Do not spend this GPU session
repairing that unrelated test. CUDA execution/target driver compatibility was
not verified during preparation.

Coordinate extension: use `coordinate-native.example.json`, read
`../track_coordinate/README.md`, keep baseline noise/Huber fixed. Do not repair
reindexed-frame mapping or switch to frozen GraphVIO silently to get a run.
Return rejection/support reasons as well as APE. Coordinate CPU audit is separate
from native VIO, and history uses image-only offsets, never fitted residuals.
