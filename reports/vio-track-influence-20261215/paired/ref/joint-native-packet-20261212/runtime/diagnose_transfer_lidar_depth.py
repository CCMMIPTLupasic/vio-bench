"""CPU diagnostic against existing LiDAR-derived M3ED depth, not inference."""
import argparse,json,os,time,traceback,hashlib
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
 if hasattr(os,'sched_setaffinity'):
  c=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,c[4:6] if len(c)>6 else c[:2])
 a.out.mkdir(exist_ok=True,parents=True)
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name='leapvo/m3ed/transfer_lidar_depth_proxy_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);task.add_tags(['cpu-only','HIG-115','transfer-diagnosis','GT-depth-proxy','review-draft']);(a.out/'clearml_task_id.txt').write_text(task.id)
 setup=dict(kg_exp_id='exp/leapvo-transfer-depthproxy-20261107-m3ed',GPU=False,method='8 saved BA windows, latest anchor frame each; reproject nearest existing event-camera LiDAR GT depth to rectified OVC using source poses and metric extrinsics; compare SGBM and optimized depths at same point',gates='GT projected3x3 finite support>=5 and max/min<1.1; source stereo validity unchanged; LR is descriptive',limits='CPU2 max600s; read existing shared source only, no downloads/new inference',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),caveat='LiDAR GT depth is a processed reference, not independent perfect truth; pose interpolation, aggregate scans and occlusions limit accuracy')
 task.connect(setup);(a.out/'setup.json').write_text(json.dumps(setup,indent=2));failure=None;start=time.monotonic()
 try:
  import cv2,h5py,yaml
  from scipy.spatial.transform import Rotation,Slerp
  from depth_policy import stereo_matcher,left_right_gate
  cv2.setNumThreads(1);raw=Path('/srv/mlteam/workspace/m3ed/car_forest_tree_tunnel');prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel');run=a.assets/'runs-detba/m3ed/full/cotracker_superpoint';I=yaml.safe_load((prep/'intrinsics.yaml').read_text());K=np.array([[I['fx'],0,I['cx']],[0,I['fy'],I['cy']],[0,0,1.]]);fB=I['fx']*I['baseline_m'];rows=[r.split(',') for r in (prep/'mav0/cam0/data.csv').read_text().splitlines() if r and not r.startswith('#')]
  with h5py.File(raw/'car_forest_tree_tunnel_data.h5','r') as data,h5py.File(raw/'car_forest_tree_tunnel_depth_gt.h5','r') as dep,h5py.File(raw/'car_forest_tree_tunnel_pose_gt.h5','r') as pose:
   assert pose.attrs['cam_name']=='/prophesee/left';ts=dep['ts'][...]*1e-6;Cn=dep['Cn_T_C0'][...];Tw=np.linalg.inv(Cn);rg=Slerp(ts,Rotation.from_matrix(Tw[:,:3,:3]));T_P_ovc=data['ovc/left/calib/T_to_prophesee_left'][...];TrectP=np.eye(4);TrectP[:3,:3]=np.asarray(I['R_rect_cam0']);TrectP=TrectP@np.linalg.inv(T_P_ovc)
   pc=data['prophesee/left/calib'];fx,fy,cx,cy=pc['intrinsics'][...];Kp=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]);D=pc['distortion_coeffs'][...];assert pc['distortion_model'][()].decode()=='radtan'
   lm=stereo_matcher(cv2,128);rm=stereo_matcher(cv2,128,True);records=[];samples=[]
   for file in sorted((run/'ba_audit').glob('*.npz')):
    s=np.load(file);pid=s['point_ids'];anchor=int(np.max(pid//100));ids=np.flatnonzero((pid//100==anchor)&(s['depth_prior_weight']>0));image_ts=int(rows[anchor][0])/1e9
    if image_ts<ts[0] or image_ts>ts[-1]:continue
    j=int(np.argmin(abs(ts-image_ts)));z=dep['depth/prophesee/left'][j];valid=np.isfinite(z)&(z>.3)&(z<200);v,u=np.nonzero(valid);pixels=np.column_stack([u,v]).astype(np.float64);rays=cv2.undistortPoints(pixels[:,None],Kp,D)[:,0];X=np.column_stack([rays,np.ones(len(rays))])*z[v,u,None]
    Timg=np.eye(4);Timg[:3,:3]=rg([image_ts]).as_matrix()[0];Timg[:3,3]=[np.interp(image_ts,ts,Tw[:,k,3]) for k in range(3)];T=TrectP@np.linalg.inv(Timg)@Tw[j];X=X@T[:3,:3].T+T[:3,3];uv=X@K.T;uv=uv[:,:2]/uv[:,2,None];uv=np.rint(uv).astype(int);inside=(X[:,2]>.3)&(uv[:,0]>=0)&(uv[:,0]<I['width'])&(uv[:,1]>=0)&(uv[:,1]<I['height']);projected=np.full((I['height'],I['width']),np.inf);np.minimum.at(projected,(uv[inside,1],uv[inside,0]),X[inside,2])
    left=cv2.imread(str(prep/'mav0/cam0/data'/rows[anchor][1]),0);right=cv2.imread(str(prep/'mav0/cam1/data'/rows[anchor][1]),0);dl=lm.compute(left,right).astype(float)/16;dr=rm.compute(right,left).astype(float)/16;lr,_=left_right_gate(dl,dr,128);count=0
    for k in ids:
     x,y=np.rint(s['point_uvrho'][k,:2]).astype(int)
     if min(x,y)<2 or x>=I['width']-2 or y>=I['height']-2:continue
     zz=projected[y-1:y+2,x-1:x+2];zz=zz[np.isfinite(zz)]
     if len(zz)<5 or zz.max()/zz.min()>=1.1:continue
     truth=float(np.median(zz));sd=float(s['depth_prior'][k]*fB);bd=float(s['point_uvrho'][k,2]*fB)
     if abs(sd-dl[y,x])>.005:raise ValueError('Stereo snapshot mismatch')
     if not .3<truth<100 or bd<=0:continue
     gd=fB/truth;samples.append(dict(frame=anchor,point_id=int(pid[k]),source_disparity_px=sd,optimized_disparity_px=bd,GT_proxy_disparity_px=gd,stereo_depth_over_GT=gd/sd,optimized_depth_over_GT=gd/bd,source_minus_GT_disparity_px=sd-gd,optimized_minus_GT_disparity_px=bd-gd,LR_pass=bool(lr[y,x]),GT_depth_m=truth));count+=1
    records.append(dict(window=int(s['frame']),anchor=anchor,source_depth_points=len(ids),GT_supported=count,nearest_GT_dt_s=float(ts[j]-image_ts),GT_projected_fraction=float(np.isfinite(projected).mean())));print('DEPTH_PROXY_WINDOW',anchor,count,flush=True)
   def summary(rows):
    return {key:dict(n=len(rows),median=float(np.median([r[key] for r in rows])),p10=float(np.quantile([r[key] for r in rows],.1)),p90=float(np.quantile([r[key] for r in rows],.9))) for key in ('stereo_depth_over_GT','optimized_depth_over_GT','source_minus_GT_disparity_px','optimized_minus_GT_disparity_px')} if rows else {}
   result=dict(dataset='m3ed',records=records,samples=samples,summary=summary(samples),LR_pass_summary=summary([r for r in samples if r['LR_pass']]),source_version=str(data.attrs['version']),depth_version=str(dep.attrs['version']),wall_s=time.monotonic()-start,torch_imported='torch' in __import__('sys').modules,limitations=['Small repeated spatial subset, not a full depth benchmark','LiDAR GT projection itself depends on map/pose calibration and interpolation; no perfect absolute-depth truth claim','No GT parameters enter VO; no method changed'])
  assert not result['torch_imported'];(a.out/'analysis.json').write_text(json.dumps(result,indent=2));print('DEPTH_PROXY_DONE',json.dumps(result['summary']),flush=True)
 except BaseException as e:failure=e;(a.out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 finally:
  for f in list(a.out.iterdir())+[Path(__file__)]:
   if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
  task.flush(wait_for_uploads=True);tid=task.id;task.close()
  if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:150])
 if failure:raise failure

if __name__=='__main__':main()
