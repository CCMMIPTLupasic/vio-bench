"""CPU-only decomposition of existing depth gates at immutable SP birth pixels."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
import cv2
import numpy as np
from clearml import Task
cv2.setNumThreads(1)
H=Path(__file__).resolve().parent;key=sys.argv[1];p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']==key)
sys.path[:0]=[str(H),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]
from online_depth import OnlineDepthSequence
from registered_depth import inverse_depth_prior
out=H/'missing-reasons'/key;out.mkdir(parents=True,exist_ok=False)
task=Task.init(project_name='vio-bench',task_name=f'depth-research2h/{key}/missing-birth-reasons/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
task.add_tags(['CPU-only','depth-gate-audit','review-draft'])
task.connect(dict(case=c,frames='12 evenly spaced camera frames including endpoints; noGTselection',method='Original SP queries and native opticalZ only. Partition failures by raw invalid/range/support/edge/calibratedgeometry; preserve every original gate.',limits='CPU1,120s,noGPU/NN/no newtrajectory',authorization='Additional2h depth/scale research, hard2026-12-05T07:26:04UTC'))
try:
 start=time.perf_counter();reader=OnlineDepthSequence(Path(c['prepared']),z_max=c['zmax'],max_dt_ms=c['max_dt_ms'],noise_model='disparity',sigma_disp_px=.5)
 rows=[];names=('raw_missing','too_close','too_far','support_under5','mixed_depth_edge','geometry_rejected','accepted')
 for f in np.linspace(0,len(reader.rows)-1,12).astype(int):
  stamp,image=reader.rows[f];rec=reader.frames[stamp]
  final_rho,final_precision=reader.load(stamp,image)
  query_path=Path(c['raw_cache'])/'query_points'/f'frame_{f:06d}.npz'
  with np.load(query_path,allow_pickle=False) as q:xy=q['xy'][q['valid']].copy()
  pixels=np.rint(xy).astype(int);pixels[:,0]=np.clip(pixels[:,0],0,reader.shape[1]-1);pixels[:,1]=np.clip(pixels[:,1],0,reader.shape[0]-1);x,y=pixels.T
  if rec['path'] is None:depth=np.full(reader.shape,np.nan,dtype=np.float32)
  else:
   with np.load(reader.root/rec['path'],allow_pickle=False) as z:depth=z['depth_m']
  positive=np.isfinite(depth)&(depth>0);valid=positive&(depth>reader.noise['z_min'])&(depth<reader.noise['z_max'])
  lo=cv2.erode(np.where(valid,depth,np.inf),np.ones((3,3),np.uint8));hi=cv2.dilate(np.where(valid,depth,-np.inf),np.ones((3,3),np.uint8))
  support=cv2.boxFilter(valid.astype(np.float32),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
  edge=(hi.astype(float)-lo.astype(float))>reader.noise['edge_relative']*lo.astype(float)
  base_rho,base_precision=inverse_depth_prior(depth,**reader.noise,max_precision=reader.max_precision)
  np.testing.assert_array_equal(valid&(support>=5)&~edge,base_precision>0)
  masks=[~positive,positive&(depth<=reader.noise['z_min']),positive&(depth>=reader.noise['z_max']),valid&(support<5),valid&(support>=5)&edge,(base_precision>0)&(final_precision<=0),final_precision>0]
  np.testing.assert_array_equal(np.sum(masks,axis=0),np.ones(reader.shape,dtype=int))
  counts={name:int(mask[y,x].sum()) for name,mask in zip(names,masks)};assert sum(counts.values())==len(xy)
  rows.append(dict(frame=int(f),timestamp_ns=stamp,valid_queries=len(xy),counts=counts,whole_image_accepted_fraction=float(np.mean(final_precision>0)),query_SHA256=hashlib.sha256(query_path.read_bytes()).hexdigest(),depth_SHA256=rec.get('sha256')))
 (out/'frames.json').write_text(json.dumps(rows,indent=2));totals={n:sum(r['counts'][n] for r in rows) for n in names}
 result=dict(status='done',case=key,task_id=task.id,frames=len(rows),query_points=sum(r['valid_queries'] for r in rows),counts=totals,CPU_wall_s=time.perf_counter()-start,source_identity=reader.identity,source_provider=reader.manifest.get('source',{}),scope='Selected12uniformframes,first-failure partition in original gate order; noGT,nochangedgates,noAPE. Raw invalid cannot distinguish truefarfromstereofailure.')
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(case=key,counts=totals)),flush=True)
except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 for file in list(out.iterdir())+[Path(__file__)]:
  if file.is_file():task.upload_artifact(file.name,artifact_object=str(file),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='see preserved gate-audit failure')
 task.close()
