# Image-supported tracker coordinate error

User authorizes code for the discussed coordinate correction and temporal-error
study, including future GPU handoff. No GPU host contact, CUDA execution or new
neural inference. Work inline in the existing isolated feature worktree.

## Method

Raw CT3 queries/tracks/confidence and their caches remain immutable. A bounded
latent correction delta belongs to a backend observation (point,target frame).
Each standard native BA iteration alternates: with current geometry fixed,
minimize a finite candidate objective over image-supported pixels; then perform
the existing pose/inverse-depth BA step holding selected pixels fixed. This is
block/IRLS optimization, not a new joint CUDA normal system or convergence claim.

Image support: anchored source patch, dense ZNCC search around raw CT3 pixel,
texture/conditioning, unique peak, bounded LK subpixel proposal and reverse check.
LK and patch score are one evidence source, not independent likelihood factors.
Search radius20px is configurable in original rectified pixels, not CT3 sigma.
Only candidates within a configurable small basin of the unique image optimum
may be used by geometry. Flat/repeated/border/occluded cases preserve raw pixels.

Objective: current visual IRLS quadratic + lambda*(1-ZNCC) + correction prior;
optional causal history prior from past IMAGE-only offsets (never fitted
reprojection residuals). Include target-depth Huber cost when eligible. Freeze
candidate depth availability to that at the image-only optimum so a hole cannot
win by removing a factor. Source depth/ray remains conditioned, not corrected.
Depth is sampled at selected pixels by the original registered-depth provider.
Raw-confidence depth weight is explicitly retained as a heuristic for the same
original track, not a newly calibrated score; original raw XY must match before
any corrected association can reuse it. Scope/threshold/power stay configurable.

No existing image refiner, GraphVIO/frozen-measurement backend or unqualified
registered-depth modes may silently claim this integration. Structure-only
initialization preserves raw measurements and increments an explicit counter.
Reject incompatible configured backends before model loading. Plain RGB-D and
standard gyro-prior BA supported; native actual CUDA behavior remains untested.

## Boundaries

- coordinate_image.py: validated JSON configuration, bounded patch/LK evidence.
- coordinate_factor.py: candidate objective, depth/support and causal history.
- coordinate_runtime.py: Torch-boundary adapter, raw associations, audit files.
- prepare.py: strict patch of qualified snapshot; default off; all source hashes.
- audit.py: CPU image/track-cache replay and temporal CT3-minus-image diagnostics;
  first-admitted point/frame deduplication; causal time ordering; no GT fitting.
- gpu_handoff jobs: same-cache baseline/soft + coordinate/history variants, hashes,
  timeout/resume/ClearML/common-GT APE; no execution by default.

## Validation

Synthetic translated/textured/brightness-changed frames and known raw offsets;
flat/edge/repeated texture, bounds/FB failure, wrong geometry, depth edge/hole,
confidence association tampering, temporal future/permutation/replay controls.
Exercise actual patched native BA adapter and TrackedDepth on CPU, not only
source strings. Replay saved FoMo image input as an interface smoke only; it is
not CT3 accuracy. Package scripts/configs/snapshots/inputs/tests in an archive.
