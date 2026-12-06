"""Frozen GT-triangulated diagnostic reference; never consumed by odometry."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from clearml import Task
H=Path(__file__).resolve().parent;p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']=='m3ed')
sys.path[:0]=[str(H/'jobs/m3ed/all'),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]
from online_depth import OnlineDepthSequence
from temporal_depth_birth_only import sample_maps
out=H/'depth_reference';out.mkdir(exist_ok=True)
task=Task.init(project_name='vio-bench',task_name='depth-research5h/m3ed/GT-depth-reference-CPU/20261204',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
task.connect(dict(method='Identical archived moving-depth DLT gates; extend export to per-observationGT Z for NN evaluation only',counts=[171,201,301,501,751,901,971,1025],GPU=False,GT_in_odometry=False,limits='CPU1,180s,no paidresources',source=str(Path(__file__))))
(out/'task.json').write_text(json.dumps(dict(id=task.id)))
try:
 start=time.perf_counter();reader=OnlineDepthSequence(Path(c['prepared']),z_max=c['zmax'],max_dt_ms=0,noise_model='disparity',sigma_disp_px=.5)
 I=reader.intrinsics;ic=np.asarray(I['T_imu_rect']);fb=I['fx']*I['baseline_m'];times=np.array([t for t,name in reader.rows])*1e-9
 gt=np.loadtxt(Path(c['prepared'])/'gt_tum.txt');rot=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]));observations=[];windows=[];hashes={};point_id=0
 for count in (171,201,301,501,751,901,971,1025):
  cache=Path(c['raw_cache']);file=cache/'track_cache'/f'frame_{count:06d}.npz';z=np.load(file);q=z['queries'][0];tracks=z['tracks'][0];visible=z['visibility'][0]>.5;first=count-12;frames=np.arange(first,count);tt=times[frames]
  for local in np.unique(q[:,0].astype(int)):np.testing.assert_array_equal(q[q[:,0]==local,1:],np.load(cache/'query_points'/f'frame_{first+local:06d}.npz')['xy'])
  rb=rot(tt).as_matrix();pb=np.column_stack([np.interp(tt,gt[:,0],gt[:,i]) for i in (1,2,3)])
  rc=rb@ic[:3,:3];pc=pb+np.einsum('nij,j->ni',rb,ic[:3,3]);cw=rc.transpose(0,2,1);Pall=np.concatenate([cw,-np.einsum('nij,nj->ni',cw,pc)[...,None]],axis=2)
  baseline=float(np.linalg.norm(np.ptp(pc,axis=0)));maps=[reader.load(*reader.rows[f]) for f in frames];valid_points=0;stereo_points=0;ratios=[]
  for j in range(len(q)):
   born=int(q[j,0]);select=np.flatnonzero(visible[:,j]&(np.arange(12)>=born));xy=tracks[select,j]
   if len(select)<4:continue
   norm=np.c_[(xy[:,0]-I['cx'])/I['fx'],(xy[:,1]-I['cy'])/I['fy'],np.ones(len(xy))];P=Pall[select]
   A=np.stack([norm[:,0,None]*P[:,2]-P[:,0],norm[:,1,None]*P[:,2]-P[:,1]],axis=1).reshape(-1,4);_,_,vt=np.linalg.svd(A,full_matrices=False)
   if abs(vt[-1,3])<1e-12:continue
   world=vt[-1,:3]/vt[-1,3]
   camera=np.einsum('nij,j->ni',cw[select],world)-np.einsum('nij,nj->ni',cw[select],pc[select]);Z=camera[:,2]
   uv=camera[:,:2]/Z[:,None]*[I['fx'],I['fy']]+[I['cx'],I['cy']];res=np.linalg.norm(uv-xy,axis=1)
   rays=(world-pc[select]);rays/=np.linalg.norm(rays,axis=1)[:,None];parallax=float(np.degrees(np.arccos(np.clip((rays@rays.T).min(),-1,1))))
   if not (baseline>.1 and parallax>=1 and np.median(res)<=2 and np.quantile(res,.9)<=4 and (Z>.3).all() and (Z<100).all()):continue
   rows=[];point_ratios=[]
   for k,local in enumerate(select):
    if local==born:continue
    rho,prec,ok=sample_maps(*maps[local],tracks[local,j:j+1]);r=float(rho[0]);has_stereo=bool(ok[0] and r>1.5/fb)
    rows.append(dict(frame=int(frames[local]),xy=tracks[local,j].tolist(),GT_Z=float(Z[k]),stereo_valid=has_stereo,stereo_corrected_Z=1/r if has_stereo else 0.,stereo_raw_Z=1/(r-1.5/fb) if has_stereo else 0.,point=point_id,window=count))
    if has_stereo:point_ratios.append((1/r)/Z[k])
   if not rows:continue
   observations.extend(rows);point_id+=1;valid_points+=1
   if point_ratios:stereo_points+=1;ratios.append(float(np.median(point_ratios)))
  windows.append(dict(count=count,all_quality_points=valid_points,stereo_supported_points=stereo_points,corrected_ratio_median=float(np.median(ratios)) if ratios else None));hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 arrays={k:np.asarray([r[k] for r in observations]) for k in observations[0]};np.savez_compressed(out/'observations.npz',**arrays)
 summary=dict(status='done',task_id=task.id,windows=windows,quality_points=point_id,observations=len(observations),frames=len(np.unique(arrays['frame'])),CPU_wall_s=time.perf_counter()-start,source_sha256=hashes,scope='Selected CT3 multiviewGT diagnostic, not LiDAR depth truth, not full-route accuracy. GT not passed to any odometry or NN input.')
 (out/'result.json').write_text(json.dumps(summary,indent=2))
except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 for f in list(out.iterdir())+[Path(__file__)]:
  if f.is_file():task.upload_artifact(f.name,artifact_object=str(f),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='see preserved error')
 task.close()
