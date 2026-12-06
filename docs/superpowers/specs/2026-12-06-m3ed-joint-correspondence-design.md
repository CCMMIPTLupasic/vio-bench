# M3ED: consistent visual and depth correspondence rejection

The requested outcome is lower M3ED direction error through reliable metric
correspondences. Source baseline: `2b11bb7`, with the executed M3ED BA entry
and eight frozen windows from the completed 6 December root-cause study.

The existing native-rate LK gate checks source/target image cycles and CT3
agreement, but only gates repeated depth. Rejected associations can still enter
the visual normal equations. The executed BA consumes visual weights before
adding tracked-depth rows, so the common gate must run at BA entry.

## Approaches

* Reweight depth by a small coefficient: previous controlled probes regressed.
* Replace CT3 coordinates with LK: changes both the measurements and their depth
  association; saved probes did not establish a direction advantage.
* Gate both visual and depth factors with the existing image consistency test:
  selected as the smallest independent, auditable intervention.

## Contract

An opt-in `VIO_ONLINE_LK_GATE_VISUAL=1` requires the existing native HDF5 LK
input. Apply the same existing FB <0.35px and CT3/LK <=1px criteria before
visual residual weighting. Keep accepted weights bitwise unchanged, zero
rejected/nonfinite-weight rows without changing the caller's tensor, and pass those
weights into the existing depth activation path. Keep audit input weights raw.
Reject nonfinite target coordinates before BA: a zero weight cannot remove NaN
from downstream residual multiplication. This fail-closed guard was added after
independent review of the actual executed BA.
Only observed native frames may be read. The default generated runner remains
unchanged. Report visual/depth counters separately.

GT is evaluation-only. Do not infer full-route improvement from fixed-rotation
CPU proxies. No new GPU job or billed resource is authorized by this patch.
All method metrics stay separate from the previous published benchmark.
