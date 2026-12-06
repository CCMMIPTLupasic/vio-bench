"""Preregister bounded live-scale and learned-depth feasibility jobs."""
import json,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
grant=json.loads((D/'plan.json').read_text())
base=dict(review='draft',author='codex',date='2026-12-04',status='planned')
items=[]
for policy in ('live_all','live_late'):
 for mode in ('smoke','full'):
  items.append((f'depth5h-m3ed-{policy.replace("_","-")}-{mode}-20261204',dict(where='sshgpu existingRTX5060Ti;torch2.8cu128,private driver shim,tmpfs',data='M3ED tree_tunnel first12s' if mode=='smoke' else 'M3ED tree_tunnel complete1027frames',cam='Existing SP/CT3 cached queries/tracks, corrected prepared opticalZ; fresh rectified left/right PNG for anchors',imu='Gyro only, past-only left hold; accelOFF; raw gyro rotated IMU->camera from sidecar',method='Visual+gyroheading, '+policy+' target-depth policy; synchronous sparse stereo240corners,1.8s every9s',geometry='Inherited M3ED+1.5px nominal; donor past-only shrunk four-view self-calibration; sharedcameraK and baseline',scale='Completed stereo windows; alpha.5,proposalclip.8..1.25,minchords1m; centered3pose endpoint after neighbor; futuresteps only',code='tools/depth_research_5h/live_scale.py,prepare_live.py; donor2b11bb72bf9d3a19d1aaba0fd8efd9a1df556bbc AST-extracted functions, SHA recorded',eval='Full:1191sameGT,oneglobalSE3scale1; compare rawheading and corrected, prefixcausality, measured costs including fresh sparse stereo',limits='2700s/job, user5h absolute '+grant['deadline_UTC']+'; existingGPU,serial,no paidresources',runtime_scope='Fresh sparse stereo+cachedBA; no SPCT3 inference; p50/p95,wall/record,RAM,own/deviceGPU',clearml='Perjob depth-research5h; metrics JSONartifact preserved if scalar quota rejects'),f'exp/depth5h-m3ed-{policy[5:]}-full-20261204'))
for model in ('ffs','unidepth'):
 for case in ('m3ed','terrasentia','rosario','park','garden'):
  items.append((f'depth5h-{case}-{model}-probe-20261204',dict(where='sshgpu existingRTX5060Ti16GB; torch2.8cu128 private environment/tmpfs',data=case+' existing shared rectified stereo images;12 evenly spaced frames after startup, deterministic',cam='LeftRGB, published intrinsics; FFS also right image; no pose/GT input',imu='none; accelerometerOFF',model='FFS23-36-37,officialDrive id1W1V1H64l9bAi97boEQQ2ueNzzGmSMz-E,8iterations,maxdisp192,AMP' if model=='ffs' else 'UniDepthV2vits14,HF038c238f06c87b6c2f5b3749fd51fbf442b1f218,publishedK,nativeinfer',code='FFS476f4249561f7c79ca707326954f9255643412a6' if model=='ffs' else 'UniDepth8d8cfe4c7ee15297099983607febf0d4f32eb3d6; lazy wandb training import only',eval='Feasibility,cold/warm latency,allocated/reserved,own/deviceGPU,RAM,finitecoverage,disparity agreement with sparse image matches; noGTaccuracy orAPE claim',geometry='FFS needs rectified pair. Rosario re-rectify explicitR,t or declare unsupported, never silently assume horizontal disparity. M3ED NNraw disparity without inherited empirical+1.5',limits='600s/job, absolute '+grant['deadline_UTC']+'; serial existingGPU,no paidresources',clearml='Perjob task,params,source,metrics JSONartifact; scalar quota may reject'),None))
for slug,cfg,parent in items:
 p=R/'kg/nodes/exp'/f'{slug}.md';assert not p.exists(),p
 node=dict(base,config=cfg,raw=[dict(kind='setup',uri='proj://tools/depth_research_5h/register_aux.py'),dict(kind='grant',uri='proj://results/depth-research-5h-20261204/plan.json')])
 if parent:node['parent']=parent
 s='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nPreregistered before execution. n=1; feasibility probes are not trajectory evaluations.\n';assert len(s.encode())<3000
 p.write_text(s)
print('Registered',len(items),'auxiliary jobs')
