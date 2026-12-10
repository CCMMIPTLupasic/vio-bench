# Tracker coordinate factor implementation plan

> **For agentic workers:** Use executing-plans inline, TDD per task; independent final review.

**Goal:** Prepare runnable image-supported coordinate factors, causal temporal
analysis and reproducible native GPU commands without GPU access.
**Architecture:** CPU image evidence and bounded coordinate minimization wrap
standard native BA; raw caches and source rays immutable. Generic cache audit
uses the same evidence implementation. Extend the existing GPU handoff matrix.
**Tech Stack:** NumPy, OpenCV, SciPy (existing), PyTorch only at native boundary.
**Spec:** docs/superpowers/specs/2026-12-10-track-coordinate-factor-design.md

## Global constraints

No GPU host/CUDA/model calls. Existing isolated worktree; default method off.
No GT-controlled tuning. Depth provider remains exact registered optical-Z.
Coordinate patch is a block/IRLS approximation; frozen GraphVIO rejected.
User already requests implementation; no additional design/plan approval gate.

## Review focus

Raw/corrected confidence identity; mismatched depth pixel and depth-hole reward;
future-history leaks or duplicate observation counting; ambiguous/low-texture
patch accepting wrong geometry; plan/resume missing code/config fingerprints.

## Task1: Image evidence and candidate factor

Files tools/track_coordinate/coordinate_image.py, coordinate_factor.py and tests.
- [x] RED translated/brightness/flat/edge/repeated/bounds tests; run FAIL.
- [x] Implement Config/load_config and image_evidence(source,target,anchor,raw).
- [x] RED geometry pull/depth-hole/confidence/causal-history tests; run FAIL.
- [x] Implement select_candidate(evidence,projection,weights,depth,prior), history.
- [x] Run CPU tests; record real expected behavior and numerical limits.

## Task2: Native integration

Files coordinate_runtime.py, tools/track_confidence/prepare.py and integration tests.
- [x] RED actual patched BA invocation and registered-depth coordinate association.
- [x] Add JSON flag/preflight validation; install bounded image loader and factor.
- [x] Hook BA after projection before residual construction; no in-place edits.
- [x] Verify confidence against original XY for explicitly recorded corrections.
- [x] Run existing confidence/default behavior tests plus native CPU integration.

## Task3: Audit and GPU matrix

Files audit.py, temporal.py, GPU jobs/configs/docs/tests.
- [x] RED actual audit CLI and same-cache native plan/dependency tests.
- [x] Implement cache-window audit with exact frame mapping, point/time IDs,
  provenance, confidence association, first-observation dedup and temporal report.
- [x] Add coordinate and history+soft variants to matrix and shared APE.
- [x] Verify no-execute plan and compatibility failures before model loading.

## Task4: Evidence and delivery

- [x] CPU saved-image smoke; compile/lint/targeted/full tests, preserve failures.
- [x] Independent read-only review; fix important findings with RED/GREEN.
- [x] Commit/push feature branch; package all sources/configs/reference runtime
  and small input, verify unpacked archive. Record draft KG results.

Ruling: implement finite image-supported block/IRLS coordinate optimization,
not a CUDA solver rewrite. Native frozen GraphVIO is explicitly unsupported;
pretending revised pixels were new graph factors would invalidate the objective.

Verification:67 targeted CPU tests; full73passed/1known DBA-Fusion fixture failure. Actual synthetic-image audit9/9, saved real SceneTracker audit0/72 with strict defaults unchanged. Actual native preparer and15-job no-execution plan passed. Independent review findings reproduced RED/GREEN. CUDA, runtime speed and VIO accuracy unverified.
