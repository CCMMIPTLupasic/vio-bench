"""Register stronger controls before computing their scores."""
import json
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
base=json.loads((OUT/'setup.json').read_text())
variants=['random_equal_count','random_depth_spatial','visual_depth_confidence_path']+[f'gauge_{t}_{p}' for t in ('ct3','lk_proxy','ct3_refined') for p in ('source','target','both')]
config=dict(where='UserMacCPU,noGPU/paidresources',data=base['config']['data'],inputs=base['config']['inputs'],
 method='Randomcontrols:100seeds,exactsame11movingpairs andkeptpointcounts; uniform vs4sourceinverse-depthquantiles x4imagequadrants. SolveexistingGTrotationtranslation withoriginalCT3coordinates/nativeZ.',
 depth_reference='TriangulateeachCT3/LK/refined withGTcameraposes onidentical3wayframes; requireall3references>=4obs,baseline>.1m,parallax>=1deg,medianres<=2px,p90<=4px,allZ .3..100m. BirthZcomparesidenticalsourcepixel; LK targetcoords independentofCT3 exceptseed/eligibility.',
 gauge='Diagnosticglobalmetricgain withshape/GTposesheldcorrect: rho_pred=a*rho_ref,s=1/a. Sourcepriors onceatbirth vs targetpriors onceperpoint/frame vsboth; actualprecision weights,capped1e6,IRLSHuber3normalizedsigma. Not VO/APE or GTchosenmethodcoefficient.',
 confidence='ReadactualnativeTrackedDepthsourceAST: active=visual_weight>0,then depthweight=precision*Huberdepthresidual. Executeexactnumpyactiveexpression across1,1e-3,1e-8,0; do not pretendtorchBA executed.',
 selection='All8frozenwindows inclstationary; GTreferencegates onlydiagnostic; no newGTtunedruntimeparameter. Randomreplicatesnotindependenttrajectories.',
 limits='Userhour ends2026-12-06T08:40:48UTC; CPUonly,freezecompute08:30UTC forreport. No newGPU dueconnectivity, no purchases.',authorization=base['config']['authorization'])
(OUT/'amendment2.json').write_text(json.dumps(dict(config=config,variants=variants,stage='Exploratory extension after initialdiagnostics; fixedbefore these scores'),indent=2))
for v in variants:
 cfg=dict(config,variant=v)
 node=dict(status='planned',review='draft',date='2026-12-06',author='codex',config=cfg,raw=[dict(kind='setup',uri='proj://results/m3ed-root-cause-20261206/amendment2.json')])
 text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nRegistered before this additional diagnostic. Earlier results retained.\n';assert len(text.encode())<=3000,(v,len(text.encode()))
 p=ROOT/'kg/nodes/exp'/f'm3ed-rootcause-{v.replace("_","-").lower()}-20261206.md';assert not p.exists();p.write_text(text)
print('Registered',len(variants),'additionalCPUcontrols')
