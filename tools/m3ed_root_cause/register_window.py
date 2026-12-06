"""Register a diagnostic cost-level intervention, not an estimator benchmark."""
import json
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
variants=[f'window_{support}_{prior}_{depth}' for support in ('all','image') for prior in ('source','both') for depth in ('corrected','raw')]
config=dict(where='UserMacCPU,NumPySchur/analyticJ; noGPU/noTorch',data='Same8frozen12frameM3EDwindows,originalCT3coords andsource/targetrho',
 method='Translation+landmarkinverse-depth windowBA proxy. CameraR heldGT; C0fixed. InitializeC atGT andrho byGT+CT3DLT elsemedianvalidsource. VisualHuber2px,sigma1px; sourceGaussianprior,trackedtargetHuber3sigma; actualsavedrho precision.',
 variants='allCT3 vs imagecycleintersection support; sourceprior only vs source+target; nativecorrectedrho vsundo+1.5px. No coordinate replacement. All8armsfixedbefore scores.',
 eval='25GN/Schursteps,LM1e-4diag,5stepbacktracks,positive rho[1e-3,3.333]. Checkcostdecrease andJacobian onsynthetic; outputwindowtranslation gainvsGT,notfulltrajectoryAPE.',
 limits='CPU<10min; wholeuserhourdeadline08:40:48UTC. Not originalCUDA BA: fixedrotations/Huber/weights andno lifecycle/marginalization; proxyonly.',
 purpose='Checkwhetherbiaseddepthlikelihood canmove acorrectinitializedmetricshape,andwhether pointselection or targetprior changesdirection. Doesnot prove unique fullmethodrootcause.',authorization='06Dec user requests rootcause study,explicit1hour')
(OUT/'amendment3.json').write_text(json.dumps(dict(config=config,variants=variants),indent=2))
for v in variants:
 node=dict(status='planned',review='draft',date='2026-12-06',author='codex',config=dict(config,variant=v),raw=[dict(kind='setup',uri='proj://results/m3ed-root-cause-20261206/amendment3.json')])
 p=ROOT/'kg/nodes/exp'/f'm3ed-rootcause-{v.replace("_","-")}-20261206.md';assert not p.exists();text='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nRegistered before this cost-level proxy.\n';assert len(text.encode())<=3000;p.write_text(text)
print('Registered8windowBAproxies')
