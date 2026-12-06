"""Preregister this renewed2h authorization; numerical methods remain frozen."""
import json,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
g=json.loads((D/'grant.json').read_text())
jobs=[(case,policy,0) for case in ('park','garden') for policy in ('metric_consensus','point_budget','birth_only')]
jobs += [('terrasentia',f'{family}_seed{seed}',seed) for seed in (1,2) for family in ('all','mono_raw')]
for case,variant,seed in jobs:
 family=variant.split('_seed')[0]
 parent=f'exp/depth5h-{case}-{family.replace("_","-")}-full-20261204'
 for mode in ('smoke','full'):
  node=dict(review='draft',author='codex',date='2026-12-05',status='planned',parent=parent,config=dict(where='Existing sshgpu RTX5060Ti,torch2.8cu128,privateELF64driver580.178.04,tmpfs',data=case+(' complete prepared sequence' if mode=='full' else ' first12s'),cam='Same immutable SuperPoint/CoTracker3 queries/tracks; same prepared depth bytes and calibrated geometry as5h stage',imu='Live past-only gyroheading; accelerometerOFF; no BA inertial factors',method=family,seed=f'Global/frontend seed0 remains fixed for cache identity; only initial missing-depth seed={seed} for paired numerical sensitivity',depth='Recorded target-depth maps unchanged. Neural family fills only missingbirth with25%relative heuristic noise,besthalf predictedlogerror; all uses recordedpriors only',policy='Frozen5h policies; metricconsensus uses independentstereo3D translation proposals withBArotations; pointbudget1/N target precision; birthonly no targetfactors',model='UniDepthV2vits14,HF038c238f06c87b6c2f5b3749fd51fbf442b1f218,publishedK' if family=='mono_raw' else 'No freshNN; frontendcached',eval='Full-route APE RMSE, oneglobalSE3scale1; sameGTintersections,coverage,as-emitted; Terra planarGPS limitation',runtime='CachedSPCT3BA+gyro; neuralfamily includesfreshUniDepth. Wall/record,p50/p95,allocated/reserved,own/deviceNVML,RAM; foreignPIDs tagged',limits='Newuser2h grant,deadline '+g['deadline_UTC']+' reserve600s;2700s/job; ourGPUserial,foreign allowed>=3GiBfree; no paidresources',code='tools/depth_research_2h generated job-source plus frozen tools/depth_research_5h methods; SHA in stage-prepared.json',clearml='Perjob depth-research2h params/metricsJSON/artifacts; scalar quota may reject'),raw=[dict(kind='grant',uri='proj://results/depth-research-2h-20261205/grant.json'),dict(kind='setup',uri='proj://results/depth-research-2h-20261205/stage-prepared.json')])
  path=R/'kg/nodes/exp'/f'depth2h-{case}-{variant.replace("_","-")}-{mode}-20261205.md';assert not path.exists()
  s='---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nRegistered beforeGPU; primarysix before optionalpaired initializations. NoGT-driven tuning.\n';assert len(s.encode())<=3000,(path,len(s.encode()));path.write_text(s)
print('Registered20 primary/sensitivity smoke/full jobs beforeexecution')
