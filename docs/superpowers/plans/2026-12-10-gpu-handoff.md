# GPU execution handoff implementation plan

User asks for prepared code only, explicitly without GPU access. Execute inline
in the existing isolated worktree; never contact a GPU host or execute CUDA.

Goal: a portable bundle with pinned RGB-D models/checkpoints, configurable CUDA
runner, deterministic job plans, CT3 confidence capture/replays and collection.
SceneTracker/DELTA remain raw-track trials; no claim of native VIO integration.

Architecture: reuse current adapters and strict confidence runtime preparer.
Explicit device defaults to CPU. GPU planning/preflight never probes CUDA or
loads a model. Sequential execution is a later operator action. Native LEAP/CT3
uses the operator's qualified environment; bootstrap a separate raw-model env
to avoid breaking compiled native extensions. Manifest supplies real data paths,
baseline arguments, time/memory limits and ClearML project. Do not guess missing
calibration, initial noise settings, GT orientation or cache compatibility.

- [x] RED/GREEN tests for device placement (using torch meta, no CUDA), nonfluent
  eval, preflight without CUDA, timing/memory bookkeeping and CPU compatibility.
- [x] Enable explicit CUDA device and memory cap in raw tracker CLI; synchronize
  timing and export hardware/peak memory only during explicit inference.
- [x] RED/GREEN job-plan tests: portable paths, matched CT3 caches, thresholds,
  dependencies, no execution by default, resume fingerprints and failed jobs.
- [x] Implement sequential manifest runner, ClearML logging on explicit execution,
  per-job timeout/logs/receipts and metrics collection; no shell eval.
- [x] Add pinned bootstrap/assets recipes, input/export helpers as needed,
  runnable smoke config, native-baseline template and a concise operator brief.
- [x] Exercise the actual dry-run CLI, CPU preflight and collector. Package code,
  small saved smoke input and optional local pretrained checkpoints; exclude
  credentials and unrelated data. Verify archive/checksums.
- [x] Independent read-only review, required CPU checks, publish feature branch
  and record preparation-only status in KG.

Review focus: accidental GPU execution in plan mode, calibration/query tensors
left on CPU, async CUDA timing, dataset/head/cache identity, failed capture
feeding later jobs, incompatible resume and environment mutation. Tests must
cover actual subprocess/CLI persistence, not just generated source text.

Verification:45 targeted CPU tests; full suite51 passed/1 known DBA-Fusion fixture failure. Both real pretrained models passed on CPU. Actual plan CLI and exporter CLI passed. CUDA never executed.
