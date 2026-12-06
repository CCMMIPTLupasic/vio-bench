"""Conservative support/depth attribution after observing sparse shared support."""
import json
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
base=json.loads((OUT/'setup.json').read_text());variants=[f'ct3_all_{d}_{r}' for d in ('corrected','raw') for r in ('GT','gyro')]+['scale_evidence_corrected','scale_evidence_raw']
amendment=dict(reason='Original12arms have20pairs/11moving due3waytrackintersection. Separate allCT3support from coordinate refinement; test depth-only vs 2D-only scale evidence under SAME GTmotiondirection/rotation.',
 variants=variants,method='AllCT3source-depth points>=10,unchanged2DHuber2px solve. Additional oracle1Dscale: source3D heldfixed, project with s*GTtranslation. Compare target2D fit vs targetrho fit on exactsamebothdepth support,Huber3sigma using sigma_rho=.5/fb; bounded s[.2,2].',
 caution='Oracle diagnosis,not usable estimator. Depth-only fit uses no target2D after support sampling; original map sampledatCT3pixels stilldepends trackassociation. MP4proxy remains limitation. Samepoint matchedCT3 geometry added without changingoriginalalltrackmetrics.',
 parameters_fixed_before_additional_scores=True)
(OUT/'amendment1.json').write_text(json.dumps(amendment,indent=2))
for v in variants:
 cfg={k:base['config'][k] for k in ('where','data','inputs','limits','authorization','identifiability')};cfg.update(method=amendment['method'],variant=v)
 node=dict(status='planned',review='draft',date='2026-12-06',author='codex',config=cfg,
 raw=[dict(kind='setup',uri='proj://results/m3ed-root-cause-20261206/amendment1.json')])
 p=ROOT/'kg/nodes/exp'/f'm3ed-rootcause-{v.replace("_","-").lower()}-20261206.md';assert not p.exists()
 text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nRegistered before additional scores. All original results retained.\n';assert len(text.encode())<=3000;p.write_text(text)
print('Registered6additionaldiagnostics')
