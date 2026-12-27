"""Independent evo alignment on the exact frozen common GT pairs."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from evo.core.metrics import APE,PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.core.sync import matching_time_indices
p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--reference-snapshot',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--repo',required=True);p.add_argument('--out',required=True);a=p.parse_args();sys.path.insert(0,a.repo)
from tools.native_joint.evaluation import sensor_positions
s=Path(a.snapshot);ref=Path(a.reference_snapshot);e=Path(a.evaluation);rows=[]
for r in json.loads((e/'results.json').read_text())['rows']:
 if r['status']!='evaluated':continue
 name=r['case'];case='m3ed' if name=='m3ed-restored-full' else name[:-5] if name.endswith('-full') else name;m=json.loads((e/(name+'.json')).read_text());case=m['parent_case'];lever=m['lever_in_output_frame_m'];gt=np.loadtxt(ref/'references'/case/('reference/gt.txt' if case in ['winter','summer'] else 'gt_tum.txt'),ndmin=2);shared=np.searchsorted(gt[:,0],np.asarray(m['primary']['common_GT_timestamps_s']));times=gt[shared,0];q=np.tile([1.,0,0,0],(len(times),1));truth=PoseTrajectory3D(positions_xyz=gt[shared,1:4],orientations_quat_wxyz=q,timestamps=times)
 for label,value in m['primary']['variants'].items():
  source=m['trajectory_sources'][label];path=(s if source['root']=='snapshot' else ref)/source['path'];tr=sensor_positions(np.loadtxt(path,ndmin=2),lever);ii,jj=matching_time_indices(gt[:,0],tr[:,0],max_diff=.08);unique={}
  for i,j in zip(ii,jj):
   candidate=(abs(gt[i,0]-tr[j,0]),i)
   if j not in unique or candidate<unique[j]:unique[j]=candidate
  association={i:j for j,(_,i) in unique.items()};estimate=PoseTrajectory3D(positions_xyz=tr[[association[i] for i in shared],1:4],orientations_quat_wxyz=q,timestamps=times);estimate.align(truth,correct_scale=False);metric=APE(PoseRelation.translation_part);metric.process_data((truth,estimate));rmse=float(np.sqrt(np.mean(metric.error**2)));rows.append(dict(case=name,variant=label,evo_APE_m=rmse,absolute_difference_m=abs(rmse-value['ape_rmse_m'])))
result=dict(independent_evo=True,scale=1.,max_absolute_difference_m=max(r['absolute_difference_m'] for r in rows),rows=rows)
assert result['max_absolute_difference_m']<1e-8,result
Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
