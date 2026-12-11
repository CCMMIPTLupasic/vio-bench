# One working native joint pose/bias method

User grants another3hours; explicitly requests **no ablations**, obtain a working
joint pose/bias method. Grant window13:15:57–16:15:57UTC11December2026. Existing
RTX5060Ti only, serial, CUDA allocator10GiB, CPU2, no training/paid resources or
active-environment/system-driver changes. No further permission question needed.

Use executing-plans inline and verification-before-completion; one final review.

- [x] Read existing KG joint-Schur method and actual source/dependencies.
- [x] Preserve original native visual/depth Schur, add shared AHRS and3Dbias.
- [x] RED→GREEN retained-keyframe acquisition-time mapping tests,3CPUtests pass.
- [x] Qualify existing native gyro/bias CPU tests with original GTSAM target: 11 pass.
- [ ] Run one estimate-bias method on M3ED, FoMo winter/summer, Rosario, Garden/Park.
- [ ] Evaluate saved visual baseline and new method on identical timestamp support.
- [ ] Fix technical failures; extend same method to longer routes within grant.
- [ ] Save code, metrics, bias/pose diagnostics, PDF/source archive and draft KG.

Ruling: use fresh SP/CT3 inference, not forced cached query contexts. Keyframe
retention can depend on estimated motion. Same raw frames/calibration/models,
seeds/depth/gates remain; exact future track identity is not assumed. No completed
visual trajectory is passed into the estimator. Existing saved visual is only
for independent evaluation. There is one method, no visual/fixed variant matrix.

Ruling: first7s visual initialization, then jointly estimate poses/depth/bias.
Bias is constant over current native BA window; startup mean/variance propagated
by declared walk; prior posterior not recycled. Past poses remain conditioned,
so this is not full joint fixed-lag marginalization. No accel/gravity/velocity.

Ruling: correct gyro timestamps using retained pose indices`tstamps_` into raw
`tlist`. Buffer position alone is wrong after frame omission; source uses input
counter indices. Invalid mappings fail closed; actual mapping diagnostics saved.

Ruling: FoMo sidecar lacks bias-walk field required by backend; use nominal
1e-4rad/s/sqrt(s), matching previous CPU temporal prior, explicitly not calibrated.
Other noise/calibration values unchanged; no GT fitting of method parameters.

Local reports: `/Users/higz/higz/reports/vio-native-joint-20261211-131557`.
Remote: `/home/andreyostanin/vb/native-joint-20261211-131557`.
Source native control code: previous frozen runtime, source hashb0d585...;
GTSAM reuse from`~/vb/m3ed-tight-gyro-gpu-20261208/deps`, no active env mutation.

Progress13:45UTC: native M3ED240 complete,720/720acceptedjointsteps;
no cache reads, finite complete trajectory. Independent common-support APE
8.3818397204visual→8.3971401272joint (+0.18254%); no gain claimed.
Winter600 active; no method parameters altered after GT scoring.

Verification: 157local tests pass in7.95s (joint_heading,track_geometry,
track_confidence,track_coordinate,native_joint,gpu_handoff). GTSAM11CPU tests
pass on native host. Reference archive106modules, no datasets/weights/secrets;
cold extraction checks allSHA256s and prepares byte-identical actualGPUreceipt.
ArchiveSHA256d4b39d4acdb528647667c56871e64110deffc65957895a006dd022e8ec858cfc.
One final whole-change source review requested from existing reviewer.

Final review: no Critical/Important core-solver findings. Important integration
finding: original study recorder required dense trajectory shape, conflicting
with supported keyframe deletion. Fixed postflight validation separately from
frozen running coordinator: raw processed count vs retained pose count, common
GT timestamp intersection. Preserve original state, do not erase qualification
rejections. Regression tests watched RED (missing module) then GREEN6native tests.
Ruling: frozen live coordinator is not hot-patched; independent artifact validator
is final qualification authority. Cost: recorder may label a valid retained-output
job failed; both original recorder and corrected receipt are retained for audit.
Final: minor (deferred): gyro backend does not enforce declaredIMUSHA; independent
read-only hash evidence recorded, no backend validation change in this session.
Ruling: report end-of-run retained poses and processing throughput, not as-emitted
online accuracy/latency; those artifacts were not collected.

Progress14:35UTC: all6prefixes qualified7112/7112jointsteps. Independentevo
maxdifference9.95e-12m. FoMowinterprefix-6.08%, summer+2.59%; no overallgain.
GenericfullM3ED1027/123.12s qualifiedcomputationally butAPE47.3372m, unsuitable
as our bestvisual backbone. Winterfull1122completedAPE13.0110m, no matchedfull
visualcomparison so no regression/gain attribution.
Ruling: restore frozen qualified originalM3EDlive_late visual/depth/controlled
upstream with originalSP/CT3cache; same sharedgyrobiasbackend/timefix. Cost:
this is a dataset-specific previouslyselectedpreset, not unseenvalidation;
generic47m and allfailed/interrupted attempts remain in evidence.
Ruling: originalcoordinator stoppedatwinterfullboundary; resumedcoordinator
753773 uses original16:15:57UTCdeadline, no additional budget. Remainder full
summer/Rosario/Garden/Park. NewM3EDcached allocator1GiB, below10GiB grant.
RestoredM3EDcomplete1027inputs/993append-onlyposes4.08..123.12s/188.9s;
3868/3868steps, warmup25poses before7s exactlysavedoriginalvisual dp0/dR0.
Ruling: reuse originalcausal0..4s gyro calibration for M3ED, activateafter7s;
otherdatasetnominalstartup unchanged. Biasprior notcalibratedfromvisual7s.
Important clarification: prior2.657m included savedcausal scale stage; native
originalvisual18.77316m/newjoint18.77165m under currentuniqueGTpolicy.
Sameoriginalsavedgains give2.681998m/2.700842m, +0.70%joint (no benefit).
Ruling: frozen gain replay is labelled secondaryconditionalreference comparison,
not internallyestimatedscale, not self-containedonlinejointvalidation. Source
SHA163ba5fe... verified, no newgain/GTfit, no headingpostcorrection.
Final: fixed restoration packaging dependencyonline_depth.py missing fromhelper
output: actualmissingfiletestRED, packagedexactSHA5a1ae88... andcopyGREEN.
Localfullsuite162tests pass8.03s; restorednative11GTSAMCPUtests pass8.87s.
Newrestoration adapter self-reviewed againstimmutablefrozenvisualhashes and
exactwarmupgate; sharedcorealreadyindependentreviewed, no secondreviewdispatch.
