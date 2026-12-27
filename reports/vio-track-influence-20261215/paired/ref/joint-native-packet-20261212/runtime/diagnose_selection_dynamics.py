"""CPU readback of actual selected-run states, distinct from baseline shadows."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';a.out.mkdir(parents=True,exist_ok=True)
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/actual_selection_dynamics_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);task.add_tags(['cpu-only','HIG-115','actual-run-states','review-draft']);(a.out/'clearml_task_id.txt').write_text(task.id)
 setup=dict(kg_exp_id=f'exp/leapvo-transfer-selection-20261107-{a.dataset}',GPU=False,method='Read actual baseline/random50/information50 saved BA states and selection logs, compare active stereo support/residual/depth and early3s speeds; no replayed inference',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limits='Explicit2h analysis, CPU only no paid resources');task.connect(setup);(a.out/'setup.json').write_text(json.dumps(setup,indent=2))
 import yaml
 prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/a.dataset/('sequence03' if a.dataset=='rosario' else 'tree_tunnel');I=yaml.safe_load((prep/'intrinsics.yaml').read_text());fB=I['fx']*I['baseline_m'];gt=np.loadtxt(prep/'gt_tum.txt');gt=gt[np.isfinite(gt).all(1)];gt=gt[np.r_[True,np.diff(gt[:,0])>0]];gt=gt[np.r_[True,np.any(np.diff(gt[:,1:4],axis=0)!=0,axis=1)]];arm=np.asarray(yaml.safe_load((prep/'lever.yaml').read_text())['prism']['position_in_imu']) if (prep/'lever.yaml').exists() else np.zeros(3)
 from scipy.spatial.transform import Rotation
 variants=[]
 for var in ('cotracker_superpoint','cache_random50','cache_information50'):
  run=a.assets/'runs-detba'/a.dataset/'full'/var;est=np.loadtxt(run/'traj_tum.txt');pos=est[:,1:4]+Rotation.from_quat(est[:,4:8]).apply(arm);origin=est[0,0];starts=np.arange(max(gt[0,0],est[0,0]),min(gt[-1,0],est[-1,0])-3,3)
  def chord(t,p):return np.linalg.norm(np.column_stack([np.interp(starts+3,t,p[:,i])-np.interp(starts,t,p[:,i]) for i in range(3)]),axis=1)/3
  vg=chord(gt[:,0],gt[:,1:4]);ve=chord(est[:,0],pos);moving=vg>.1;curve=dict(t_s=(starts+1.5-origin).tolist(),GT_speed=vg.tolist(),speed=ve.tolist(),ratio=[float(x) if good else None for x,good in zip(ve/np.maximum(vg,1e-20),moving)])
  states=[]
  for f in sorted((run/'ba_audit').glob('*.npz')):
   s=np.load(f);ww=s['effective_weights'].sum(1);active=ww>0;pids=s['point_ids'];kk=np.searchsorted(pids,s['kk']);used=np.bincount(kk,weights=active,minlength=len(pids))>0;dw=s['depth_prior_weight'];rho=s['point_uvrho'][:,2];sel=used&(rho>0);rr=np.linalg.norm(s['residual'][active],axis=1)
   states.append(dict(frame=int(s['frame']),t_s=float(s['timestamps'][-1]-origin),active_points=int(used.sum()),stereo_active_points=int((used&(dw>0)).sum()),stereo_fraction_of_active=float((dw[used]>0).mean()) if used.any() else None,depth_median_m=float(np.median(1/rho[sel])) if sel.any() else None,active_edges=int(active.sum()),residual_median_px=float(np.median(rr)) if len(rr) else None,prior_disparity_median_px=float(np.median(s['depth_prior'][used&(dw>0)]*fB)) if (used&(dw>0)).any() else None,source_poses=s['poses_cw'].shape[0]))
  select=[]
  if (run/'selection.jsonl').exists():
   for line in (run/'selection.jsonl').read_text().splitlines():
    r=json.loads(line);frame=min(r['frame'],len(est)-1);select.append(dict(frame=r['frame'],t_s=float(est[frame,0]-origin),selected=r['selected'],logdet=r['logdet']))
  variants.append(dict(variant=var,task_id=(run/'clearml_task_id.txt').read_text().strip(),metrics=json.loads((run/'metrics.json').read_text()),states=states,selection=select,curve=curve))
 result=dict(dataset=a.dataset,variants=variants,limitations=['Actual filtered trajectory states, not random or information selection on frozen baseline','Stored BA windows start128, cannot establish exact onset/causality inside initialization','Source starts selector at counter>=16; testing delayed selection would require a new authorized inference run'])
 (a.out/'analysis.json').write_text(json.dumps(result,indent=2));print('SELECTION_DYNAMICS_DONE',a.dataset,flush=True)
 for f in list(a.out.iterdir())+[Path(__file__)]:
  if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
 task.flush(wait_for_uploads=True);task.close()

if __name__=='__main__':main()
