# Image-supported tracker coordinate factor

Experimental code, **off by default**. No GPU host contact, CUDA execution or new
model inference during preparation. Real CUDA/native accuracy is unverified.

The raw CT3 pixel is `u`. The backend observation is `u + delta`. At each
standard BA iteration, fixed geometry supplies a visual IRLS quadratic; a finite
coordinate block chooses a pixel inside the independently supported image basin:

```
0.5 * sum(w_visual * (projection - candidate)**2)
+ photo_weight * (1 - patch_ZNCC(candidate))
+ 0.5 * correction_precision * ||candidate - raw||**2
+ 0.5 * history_precision * ||candidate - raw - past_image_offset||**2
+ eligible_target_depth_Huber_cost(candidate)
```

The existing pose/inverse-depth BA then runs with these pixels fixed. This is
block/IRLS optimization, not a simultaneous CUDA delta normal system or a claim
of convergence. The finite candidate set contains image-supported integer pixels
and an LK subpixel candidate; it is not unrestricted continuous optimization.

`coordinate_image.py` searches a20px configurable disk in original rectified
pixels, checks source texture/aperture conditioning, unique ZNCC peak and reverse
LK. A local affine brightness normalization supports the LK proposal. ZNCC/LK
are one image pipeline, not two independent likelihoods. Only a small2px basin
around the image optimum may be selected by geometry. Flat, repeated, border,
poor appearance or failed reverse matches keep the raw measurement. This still
cannot certify physical correspondence on every scene; patches only translate
and do not model general viewpoint/occlusion changes.

`patch.json` and `patch-history.json` are versioned experimental policies, not
calibrated uncertainty. Radius20px is not CT3 sigma. Confidence remains the raw
classifier score attached to the original track, with an explicit checked
raw-to-corrected association. It is not recalibrated for the corrected pixel.

Target depth is sampled by the original registered-depth provider at the selected
pixel. Candidate availability is frozen to that at the IMAGE-only optimum:
a hole cannot remove an inconvenient factor. A thresholded/invalid raw confidence
can still disable depth. Its soft multiplier is applied to depth cost, consistent
with the final precision multiplier. Source depth/ray remains conditioned and
uncorrected. `depth_huber_sigma` must match the baseline value.

History consumes only first-admitted image offsets, not fitted geometric
residuals. A point's prior uses strictly earlier target frames already available
at the current prediction. Raw queries, tracker UV, visibility and confidence
caches stay immutable. Audit/history coordinates do not change CT3's next query.

## CPU audit, without PyTorch

Use an environment with `requirements-cpu.txt` or the already prepared environment.
With a native window exported by `tools/gpu_handoff/export_window.py`:

```bash
python tools/track_coordinate/audit.py --input window.npz \
  --config tools/track_coordinate/patch.json --out runs/image-audit
```

The window must contain `ct3_reference_uv` with matching queries. Alternatively
supply `--tracks raw-tracks.npz` from the RGB-D tracker runner; point IDs, queries
and timestamps must match exactly. That reference is labeled as an external
tracker, not automatically CT3. Visibility is optional and its absence stays
explicit. The audit uses zero geometric weight and no depth/pose optimization;
it measures image-supported disagreement, not VIO accuracy.

```bash
python tools/track_coordinate/temporal.py \
  --records runs/image-audit/observations.npz --out runs/image-temporal.json
```

For native runs, pass the `coordinate_factor/` directory. First accepted
point/frame observations are deduplicated across prediction windows. Same-time
conflicts fail. Tracks need>=5observations and>=2adjacent-frame pairs. The report
includes temporal permutation, first3-offset prediction and support counts;
`insufficient_support` is a valid result, never a fabricated score. Offsets and
matcher errors may share images; this is not correspondence GT or calibrated
covariance. A frame lag is not necessarily a fixed time interval.

## Native GPU handoff (future authorized session only)

Start with `tools/gpu_handoff/coordinate-native.example.json`. Fill canonical
native environment/runtime/ASL/GT paths and exact successful baseline argv,
including depth noise, calibration, mode, range, stride and seeds. Add separate
trial entries for ROVER Park/Garden, M3ED, Rosario, TerraSentia and FoMo seasons;
no dataset-specific baseline is guessed by this package.

```bash
python tools/gpu_handoff/run_matrix.py --manifest my-coordinate.json --check-inputs
# Actual future execution only when authorized:
python tools/gpu_handoff/run_matrix.py --manifest my-coordinate.json --execute --resume
```

The strict preparer copies qualified native modules, validates coordinate profiles
before capture, adds `--track-coordinate-config`, and hashes patched/added modules. The matrix
also hashes the entire prepared runtime, including unchanged modules.
Capture and the six existing confidence controls stay raw. Three added variants
share those caches: image coordinate / image+soft / image+history+soft. Every
coordinate variant gets a CPU temporal-analysis job; all comparable trajectories
enter the same shared-GT SE3 position APE evaluation (scale1). ClearML/logging,
sequential execution, timeouts, failure preservation and resume hashes come from
the existing handoff. No GPU/model/ClearML calls occur in plan mode.

Supported: standard native registered tracked-depth BA, optionally its usual gyro
priors. **Frozen GraphVIO and the old image refiner are rejected in preflight.**
Structure-only initialization preserves the original measurements and is counted.
The qualified cache/depth contract indexes selected ASL rows directly: if native
`tstamps_` shows a reindexed/skipped buffer, the factor fails before reading the
wrong image. Such runtimes require an explicit shared image/depth/cache mapping;
this package does not guess it or silently change the baseline protocol.

## Outputs and checks

`coordinate_factor/summary.json`, per-prediction NPZ, and `latest.json` record raw,
image-only and geometry-selected pixels, costs, reasons, history prior and IDs.
The backend bridge verifies corrected pixels against these records before
reusing original confidence. Raw caches remain reusable for control runs.

Synthetic CPU tests cover known image translations/brightness, ambiguity and
bounds, wrong geometry, depth-hole avoidance, soft weights, history causality,
actual patched BA-prefix/depth integration, CLI output and temporal deduplication.
The CPU integration substitutes projection inputs and does not qualify CUDA ABI,
full BA convergence, speed or dataset APE. All defaults need a controlled transfer
benchmark; no accuracy improvement is claimed.

The standalone external-tracks audit verifies IDs/queries/timestamps and records
file/code hashes; it does not verify an adjacent model receipt. Verify input/output
receipt hashes separately when attributing external results to an image source.
Per-prediction NPZ preserves first admissions for temporal scoring; latest.json
records the latest geometry block. Forecast scoring checks admission availability.
