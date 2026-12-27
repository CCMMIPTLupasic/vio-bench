"""Existing frozen causal scale stage applied equally; independent GT evaluation follows."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--reference-snapshot',required=True);p.add_argument('--updates',required=True);p.add_argument('--repo',required=True);p.add_argument('--out',required=True);a=p.parse_args();sys.path.insert(0,a.repo)
from tools.native_joint.scale_reference import apply_reference_gains
from tools.native_joint.evaluation import evaluate_case
s=Path(a.snapshot);out=Path(a.out);out.mkdir(exist_ok=False,parents=True);updates=Path(a.updates);sha=hashlib.sha256(updates.read_bytes()).hexdigest()
assert sha=='163ba5fe818f66a44343b84b3b14022ccb0c0f91fc2a256fa8b82e66437bb5ee','Frozen gain source changed'
rows=[json.loads(line) for line in updates.read_text().splitlines()];ut=[r['applied_after'] for r in rows];ug=[r['gain'] for r in rows];paths=dict(visual=s/'late-restoration/baseline-visual.tum',joint=s/'runs/m3ed-restored-full/vo/all_as_emitted.txt');trajectories={}
for name,path in paths.items():
 tr=np.loadtxt(path,ndmin=2);scaled=apply_reference_gains(tr,ut,ug);np.savetxt(out/(name+'-same-causal-gains.tum'),scaled,fmt='%.12f');trajectories[name]=scaled
metadata=dict(scope='Secondary conditional reference comparison: same existing causal gain series from old originalvisual pipeline; not jointly estimated scale and not standalone online validation',gain_SHA256=sha,source_SHA256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},gain_updates=len(rows),same_original_gains_used=True,new_GT_scale_fit=False,heading_postcorrection=False,GT_loaded_after_corrections=True)
(out/'correction-protocol.json').write_text(json.dumps(metadata,indent=2));gt=np.loadtxt(Path(a.reference_snapshot)/'references/m3ed/gt_tum.txt',ndmin=2);metric=evaluate_case(gt,trajectories,np.zeros(3));metric.update(metadata);(out/'evaluation.json').write_text(json.dumps(metric,indent=2,allow_nan=False));print(json.dumps(metric['primary']['variants'],indent=2))
