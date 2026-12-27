"""CPU diagnostic interventions on frozen poses and raw IMU, never a VO run.

GT substitutions are explicitly labelled oracle diagnostics. No selected
parameter or GT-derived trajectory is promoted to an inference method.
"""
import argparse,json,os,sys,time,traceback,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval'))

def stats(x):
 import numpy as np
 x=np.asarray(x);x=x[np.isfinite(x)]
 return dict(n=int(x.size),median=float(np.median(x)),p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9)),rms=float(np.sqrt(np.mean(x*x)))) if x.size else dict(n=0)

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['rosario','m3ed'],required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only; CUDA must be hidden')
 if hasattr(os,'sched_setaffinity'):
  cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cpus[4:6] if len(cpus)>6 else cpus[:2])
 a.out.mkdir(parents=True,exist_ok=True)
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/transfer_imu_oracles_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
 task.add_tags(['cpu-only','HIG-115','transfer-diagnosis','oracle-diagnostic-not-inference','review-draft']);(a.out/'clearml_task_id.txt').write_text(task.id)
 setup=dict(kg_exp_id=f'exp/leapvo-transfer-imu-20261107-{a.dataset}',dataset=a.dataset,GPU=False,method='Frozen CT3/SP rawstride3; scale-fit tau1; prefix20/40 and rolling20-step10; GT position/rotation factorial on common overlap; prior/timing/rotation perturbation diagnostics, not method selection',GT='Oracle diagnostic only, never an inference result; Rosario GT has no orientation, GPS lever removed using visual R',prior_sigmas=dict(velocity=.05,bias=.2,gravity=.02),limits='User2h comparative analysis; CPU2 and max20min this child; no GPU/new tracker',source_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['methods/leapvo/diagnose_transfer_imu.py','methods/leapvo/inertial_scale.py','methods/leapvo/score_frontend.py']})
 task.connect(setup);(a.out/'setup.json').write_text(json.dumps(setup,indent=2));error=None;start=time.monotonic()
 try:
  import numpy as np,yaml
  from scipy.spatial.transform import Rotation,Slerp
  from scipy.optimize import least_squares
  from inertial_scale import constraints,fit_scale,GRAVITY
  from score_frontend import rigid
  prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/a.dataset/('sequence03' if a.dataset=='rosario' else 'tree_tunnel')
  run=a.assets/'runs-detba'/a.dataset/'full/cotracker_superpoint';est=np.loadtxt(run/'traj_tum.txt');imu=np.loadtxt(prep/'mav0/imu0/data.csv',delimiter=',',comments='#');imu=imu[np.isfinite(imu).all(1)];imu=imu[np.r_[True,np.diff(imu[:,0])>0]];imu[:,0]/=1e9
  gt=np.loadtxt(prep/'gt_tum.txt');gt=gt[np.isfinite(gt).all(1)];gt=gt[np.r_[True,np.diff(gt[:,0])>0]];gt=gt[np.r_[True,np.any(np.diff(gt[:,1:4],axis=0)!=0,axis=1)]]
  I=yaml.safe_load((prep/'intrinsics.yaml').read_text());tbc=np.asarray(I['T_imu_rect'])[:3,3];arm=np.asarray(yaml.safe_load((prep/'lever.yaml').read_text())['prism']['position_in_imu']) if (prep/'lever.yaml').exists() else np.zeros(3)
  tt=est[:,0];origin=tt[0];rv=Rotation.from_quat(est[:,4:8]);pc=est[:,1:4]+rv.apply(tbc);acc=imu[:,[0,4,5,6]]
  A0,b0,mid0=constraints(tt,pc,est[:,4:8],tbc,acc,1.);base20=fit_scale(A0[mid0<19],b0[mid0<19]);print('ANCHOR',a.dataset,json.dumps(base20),flush=True)
  lo=max(tt[0],gt[0,0],imu[0,0]);hi=min(tt[-1],gt[-1,0],imu[-1,0]);t=np.r_[lo,tt[(tt>lo)&(tt<hi)],hi]
  Rv=Slerp(tt,rv)(t);pv=np.column_stack([np.interp(t,tt,est[:,i]) for i in (1,2,3)])
  gg=np.column_stack([np.interp(t,gt[:,0],gt[:,i]) for i in (1,2,3)]);Ra,ta=rigid(pv+Rv.apply(arm),gg)
  Rv=Rotation.from_matrix(Ra@Rv.as_matrix());pv=pv@Ra.T+ta;pcv=pv+Rv.apply(tbc);pg=gg-Rv.apply(arm)
  cases={'visual_p_visual_R':(pcv,Rv),'GT_p_visual_R':(pg+Rv.apply(tbc),Rv)}
  if a.dataset=='m3ed':
   Rg=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t);cases.update(visual_p_GT_R=(pcv,Rg),GT_p_GT_R=(gg+Rg.apply(tbc),Rg))
  all_fits=[];matrices={};residual_records=[]
  for name,(positions,rot) in cases.items():
   A,b,mid=constraints(t,positions,rot.as_quat(),tbc,acc,1.);relmid=mid+t[0]-origin;matrices[name]=(A,b,relmid)
   ranges=[('first20',0,20),('first40',0,40)]+[(f'rolling20_{begin:g}',begin,begin+20) for begin in np.arange(0,hi-origin-20,10)]
   for label,beg,end in ranges:
    mask=(relmid>=beg+1)&(relmid<end-1)
    if mask.sum()<6:continue
    f=fit_scale(A[mask],b[mask]);f.update(case=name,window=label,start_s=float(beg),end_s=float(end),triplets=int(mask.sum()));all_fits.append(f)
    if label in ('first20','first40'):
     x=np.r_[f['scale'],f['gravity_world'],f['bias_body']];residual_records.append(dict(case=name,window=label,mid_s=relmid[mask].tolist(),residual_mps=(np.einsum('nij,j->ni',A[mask],x)-b[mask]).tolist()))
   print('CASE_DONE',a.dataset,name,flush=True)
  A,b,mid=matrices['visual_p_visual_R'];mask=(mid>=1)&(mid<19);sensitivity=[]
  for sigmab in (.02,.05,.1,.2,.5,1.):
   f=fit_scale(A[mask],b[mask],bias_sigma=sigmab);sensitivity.append(dict(kind='bias_sigma',value=sigmab,fit=f))
  for sigmag in (.005,.02,.1):
   f=fit_scale(A[mask],b[mask],gravity_sigma=sigmag);sensitivity.append(dict(kind='gravity_sigma',value=sigmag,fit=f))
  timing=[]
  for offset in np.linspace(-.1,.1,9):
   shifted=acc.copy();shifted[:,0]+=offset
   aa,bb,mm=constraints(t,pcv,Rv.as_quat(),tbc,shifted,1.);mm+=t[0]-origin;sel=(mm>=1)&(mm<19)
   if sel.sum()>=6:timing.append(dict(offset_s=float(offset),fit=fit_scale(aa[sel],bb[sel])))
  perturb=[]
  wave=np.sin(np.pi*np.clip((t-origin)/20,0,1))
  for axis in range(3):
   for deg in (-.1,.1):
    w=np.zeros((len(t),3));w[:,axis]=wave*np.deg2rad(deg);rot=Rv*Rotation.from_rotvec(w)
    aa,bb,mm=constraints(t,pcv,rot.as_quat(),tbc,acc,1.);mm+=t[0]-origin;sel=(mm>=1)&(mm<19)
    perturb.append(dict(axis=axis,peak_deg=deg,fit=fit_scale(aa[sel],bb[sel])))
  # Conditional scale-cost profile, not a calibrated likelihood/confidence interval.
  am=A[mask].reshape(-1,7);bm=b[mask].ravel();best=fit_scale(A[mask],b[mask]);x0=np.r_[best['gravity_world'],best['bias_body']];profile=[]
  for sc in np.linspace(.8,1.3,26):
   def residual(y):
    e=(am@np.r_[sc,y]-bm)/.05;rob=np.sign(e)*np.sqrt(np.where(abs(e)<=1,e*e,2*abs(e)-1));return np.r_[rob,y[3:]/.2,(np.linalg.norm(y[:3])-GRAVITY)/.02]
   opt=least_squares(residual,x0,max_nfev=300);profile.append(dict(scale=float(sc),cost=float(np.sum(residual(opt.x)**2)),success=bool(opt.success)))
  # Motion and raw sensor profiles, no differentiation of noisy GT for scale fitting.
  knot=np.arange(lo,hi-1,1.);gps=np.column_stack([np.interp(knot,gt[:,0],gt[:,i]) for i in (1,2,3)]);vel=np.diff(gps,axis=0);speed=np.linalg.norm(vel,axis=1)
  stationary=(imu[:,0]>=origin)&(imu[:,0]<origin+2);quiet_gt=(gt[:,0]>=origin)&(gt[:,0]<origin+2)
  quiet_distance=float(np.linalg.norm(gt[quiet_gt][-1,1:4]-gt[quiet_gt][0,1:4])) if quiet_gt.sum()>1 else None
  bg=np.mean(imu[stationary,1:4],axis=0) if stationary.any() and quiet_distance is not None and quiet_distance<.1 else np.zeros(3)
  gyro=[]
  for t0 in np.linspace(lo+1,hi-2,64):
   t1=t0+1;it=np.r_[t0,imu[(imu[:,0]>t0)&(imu[:,0]<t1),0],t1];w=np.column_stack([np.interp(it,imu[:,0],imu[:,j]) for j in (1,2,3)])-bg
   dR=Rotation.identity()
   for k,dt in enumerate(np.diff(it)):dR=dR*Rotation.from_rotvec((w[k]+w[k+1])*.5*dt)
   vv=Slerp(t,Rv)([t0,t1]);dv=vv[0].inv()*vv[1];row=dict(t_s=float(t0-origin),visual_vs_gyro_deg=float((dR.inv()*dv).magnitude()*180/np.pi))
   if a.dataset=='m3ed':
    rg=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))([t0,t1]);dg=rg[0].inv()*rg[1];row.update(GT_vs_gyro_deg=float((dR.inv()*dg).magnitude()*180/np.pi),visual_vs_GT_deg=float((dg.inv()*dv).magnitude()*180/np.pi))
   gyro.append(row)
  motion=dict(duration_s=float(tt[-1]-origin),selected_frames=len(est),selected_frame_dt_s=stats(np.diff(tt)),IMU_dt_s=stats(np.diff(imu[:,0])),GT_dt_s=stats(np.diff(gt[:,0])),GT_speed1_mps=stats(speed),GT_change_velocity1_mps=stats(np.linalg.norm(np.diff(vel,axis=0),axis=1)),GT_polyline_1s_m=float(np.sum(speed)),acceleration_norm_mps2=stats(np.linalg.norm(imu[:,4:7],axis=1)),accel_adjacent_difference_mps2=stats(np.linalg.norm(np.diff(imu[:,4:7],axis=0),axis=1)),gyro_norm_radps=stats(np.linalg.norm(imu[:,1:4],axis=1)),first2_GT_displacement_m=quiet_distance,gyro_bias_used=bg.tolist(),intrinsics=I,GT_orientation_available=a.dataset=='m3ed',lever_arm_m=float(np.linalg.norm(arm)),gyro_consistency_summary={k:stats([r[k] for r in gyro if k in r]) for k in ('visual_vs_gyro_deg','GT_vs_gyro_deg','visual_vs_GT_deg')})
  # Save reusable, small inputs for independent laptop verification (no images).
  np.savez_compressed(a.out/'diagnostic_inputs.npz',t=t,pc_visual=pcv,R_visual=Rv.as_quat(),pg_body_proxy=pg,imu=imu,GT=gt,tbc=tbc,arm=arm,origin=origin,**({'R_GT':Rg.as_quat()} if a.dataset=='m3ed' else {}))
  result=dict(dataset=a.dataset,anchor_original_first20=base20,common_overlap_s=[float(lo-origin),float(hi-origin)],cases=all_fits,residual_records=residual_records,prior_sensitivity=sensitivity,timing_sensitivity=timing,rotation_perturbation=perturb,conditional_scale_cost=profile,motion=motion,gyro_intervals=gyro,limitations=['Oracle substitutions are diagnostic only; no VO/inference changes','Oracle cases share common GT-supported timestamps; compare to their common-grid visual control, not original anchor','Rosario has position-only GPS GT; body-position proxy uses visual lever','Cost and sigma proxy omit visual/rotation uncertainty; not confidence bounds','Bias estimated from first2s only if position appears stationary; no calibrated noise claim'],source_SHA256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [run/'traj_tum.txt',prep/'mav0/imu0/data.csv',prep/'gt_tum.txt',prep/'intrinsics.yaml']},wall_s=time.monotonic()-start,torch_imported='torch' in sys.modules)
  assert not result['torch_imported'];(a.out/'analysis.json').write_text(json.dumps(result,indent=2));task.get_logger().report_single_value('CPU_wall_s',result['wall_s']);task.get_logger().report_single_value('original_scale20',base20['scale']);print('CPU_DONE',a.dataset,result['wall_s'],flush=True)
 except BaseException as e:error=e;(a.out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 finally:
  for f in list(a.out.iterdir())+[Path(__file__),ROOT/'methods/leapvo/inertial_scale.py']:
   if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
  task.flush(wait_for_uploads=True);tid=task.id;task.close()
  if error:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(error)[:150])
 if error:raise error

if __name__=='__main__':main()
