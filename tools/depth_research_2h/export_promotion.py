"""CPU-only sparse export for an offline independent-depth-promotion audit."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from clearml import Task
H=Path(__file__).resolve().parent;p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']=='m3ed')
sys.path[:0]=[str(H/'jobs/m3ed/all'),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]
from online_depth import OnlineDepthSequence
from temporal_depth_birth_only import sample_maps
out=H/'promotion_export';out.mkdir(exist_ok=True)
task=Task.init(project_name='vio-bench',task_name='depth-research2h/m3ed/independent-promotion-sparse-export/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
task.connect(dict(method='Sparse saved CT3+stereo samples and causal gyro rotations; separate GT pose packet for later offline evaluation only',counts=[171,201,301,501,751,901,971,1025],CPU_only=True,GT_in_method=False,limits='CPU1,180s,no newGPU/NN work',scope='Depth-promotion proxy, not trajectory evaluation'))
(out/'task.json').write_text(json.dumps(dict(id=task.id)))
try:
 start=time.perf_counter();reader=OnlineDepthSequence(Path(c['prepared']),z_max=c['zmax'],max_dt_ms=0,noise_model='disparity',sigma_disp_px=.5)
 I=reader.intrinsics;K=np.array([[I['fx'],0,I['cx']],[0,I['fy'],I['cy']],[0,0,1.]]);ic=np.asarray(I['T_imu_rect']);times=np.array([t for t,name in reader.rows])*1e-9
 gyro_path=H/'frozen_m3ed_full_gyro.txt';gyro=np.loadtxt(gyro_path);lookup={round(t,6):i for i,t in enumerate(gyro[:,0])};Rwc=Rotation.from_quat(gyro[:,4:]).as_matrix()@ic[:3,:3]
 gt=np.loadtxt(Path(c['prepared'])/'gt_tum.txt');slerp=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]));method={};reference={};sources={}
 for count in (171,201,301,501,751,901,971,1025):
  file=Path(c['raw_cache'])/'track_cache'/f'frame_{count:06d}.npz';z=np.load(file);q=z['queries'][0];tracks=z['tracks'][0];visible=z['visibility'][0]>.5;first=count-12;frames=np.arange(first,count);tt=times[frames];maps=[reader.load(*reader.rows[f]) for f in frames]
  birth=q[:,0].astype(int);valid_query=np.zeros(len(q),bool);src_rho=np.zeros(len(q));src_precision=np.zeros(len(q))
  for s in np.unique(birth):
   ids=np.flatnonzero(birth==s);original=np.load(Path(c['raw_cache'])/'query_points'/f'frame_{first+s:06d}.npz');np.testing.assert_array_equal(q[ids,1:],original['xy']);valid_query[ids]=original['valid']
   rho,precision,_=sample_maps(*maps[s],q[ids,1:]);src_rho[ids]=rho;src_precision[ids]=precision
  rho=np.zeros((12,len(q)));precision=np.zeros_like(rho)
  for j in range(12):rho[j],precision[j],_=sample_maps(*maps[j],tracks[j])
  rotations=Rwc[[lookup[round(t,6)] for t in tt]]
  for t in tt:assert abs(gyro[lookup[round(t,6)],0]-t)<1e-7
  prefix=f'w{count}_';values=dict(query=q,tracks=tracks,visible=visible,valid_query=valid_query,source_rho=src_rho,source_precision=src_precision,target_rho=rho,target_precision=precision,rotations=rotations,timestamps=tt)
  method.update({prefix+k:v for k,v in values.items()})
  rb=slerp(tt).as_matrix();pb=np.column_stack([np.interp(tt,gt[:,0],gt[:,i]) for i in (1,2,3)]);rc=rb@ic[:3,:3];pc=pb+np.einsum('nij,j->ni',rb,ic[:3,3]);reference.update({prefix+'Rwc':rc,prefix+'position':pc})
  sources[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 method.update(K=K,fb=np.array(I['fx']*I['baseline_m']));np.savez_compressed(out/'method-input.npz',**method);np.savez_compressed(out/'evaluation-only.npz',**reference)
 result=dict(status='done',task_id=task.id,CPU_wall_s=time.perf_counter()-start,windows=8,tracker_SHA256=sources,gyro_SHA256=hashlib.sha256(gyro_path.read_bytes()).hexdigest(),gyroscope='Frozen fullgyro branch from completed causalM3ED; exact timestamps only; common world rotation cancels in relativeR',GT_separated=True,GPU_work=False)
 (out/'result.json').write_text(json.dumps(result,indent=2))
except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 for f in list(out.iterdir())+[Path(__file__)]:
  if f.is_file():task.upload_artifact(f.name,artifact_object=str(f),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='see preserved export error')
 task.close()
