"""Selected saved CT3 windows; image-only predictions before separate GT eval."""
import json,os,resource,time,traceback
from pathlib import Path
import cv2,numpy as np
from clearml import Task
from sparse_stereo import SparseStereo
H=Path(__file__).resolve().parent;cfg=json.loads((H/'cpu-setup.json').read_text());out=H/'cpu-probe';out.mkdir(exist_ok=True)
cv2.setNumThreads(4)
task=Task.init(project_name='vio-bench',task_name='m3ed-sparse-stereo/cpu-probe/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
task.connect(cfg);(out/'task.json').write_text(json.dumps(dict(id=task.id)))
try:
 start=time.perf_counter();packet=np.load(H/'method-input.npz');counts=cfg['windows'];predictions={};counts_by_window=[]
 for count in counts:
  prefix=f'w{count}_';q=packet[prefix+'query'];xy=packet[prefix+'tracks'];visible=packet[prefix+'visible'];valid=packet[prefix+'valid_query'];nr=packet[prefix+'target_rho'];nw=packet[prefix+'target_precision']
  sampler=SparseStereo(cfg['stereo_root'],cfg['queries'],float(packet['fb']),cfg['zmax'],out/f'w{count}','sparse_fill')
  first=count-len(xy);sampler.frontier=first-1;r=np.zeros_like(nr);w=np.zeros_like(nw)
  for j in range(len(xy)):
   frame=first+j;sampler.frontier=frame
   assert abs(sampler.rows['cam0'][frame][0]*1e-9-packet[prefix+'timestamps'][j])<1e-7
   ids=np.flatnonzero(valid&visible[j]&(q[:,0]<=j))
   values,precision,_=sampler.sample(np.full(len(ids),frame),xy[j,ids],nr[j,ids],nw[j,ids]);r[j,ids]=values;w[j,ids]=precision
  sampler.close();predictions[prefix+'rho']=r;predictions[prefix+'precision']=w
  counts_by_window.append(dict(window=count,eligible=int(sum((valid&visible[j]&(q[:,0]<=j)).sum() for j in range(len(xy)))),native=int((nw>0).sum()),sparse=int((w>0).sum()),common=int(((nw>0)&(w>0)).sum()),recovered=int(((nw<=0)&(w>0)).sum()),stats=sampler.stats))
 np.savez_compressed(out/'predictions-before-GT.npz',**predictions)
 method_s=time.perf_counter()-start
 # Evaluation is deliberately after prediction is completed and persisted.
 from reference_eval import reference
 evaluation=np.load(H/'evaluation-only.npz');ratios={'native':[],'sparse':[]};all_sparse=[];birth={'native':[],'sparse':[]}
 for count in counts:
  prefix=f'w{count}_';truth=reference(packet,evaluation,count,details=True);nr=packet[prefix+'target_rho'];r=predictions[prefix+'rho'];nw=packet[prefix+'target_precision'];w=predictions[prefix+'precision'];q=packet[prefix+'query']
  for pid,info in truth.items():
   for frame,Z in zip(info['frames'],info['target_Z']):
    if w[frame,pid]>0:all_sparse.append(1/r[frame,pid]/Z)
    if min(nw[frame,pid],w[frame,pid])>0:
     ratios['native'].append(1/nr[frame,pid]/Z);ratios['sparse'].append(1/r[frame,pid]/Z)
     if frame==int(q[pid,0]):birth['native'].append(ratios['native'][-1]);birth['sparse'].append(ratios['sparse'][-1])
 def summarize(values):
  v=np.asarray(values);return dict(observations=len(v),median_ratio=float(np.median(v)) if len(v) else None,median_abs_relative=float(np.median(np.abs(v-1))) if len(v) else None)
 result=dict(status='done',task_id=task.id,CPU_method_s=method_s,CPU_total_s=time.perf_counter()-start,CPU_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,windows=counts_by_window,paired_GT={k:summarize(v) for k,v in ratios.items()},paired_birth_GT={k:summarize(v) for k,v in birth.items()},all_sparse_GT=summarize(all_sparse),scope='Offline selected-window depth diagnostic; GT triangulation reference, not LiDAR truth; window input only available at windowend; no trajectoryAPE or online claim',GPU_work=False)
 assert result['paired_GT']['native']['observations']==result['paired_GT']['sparse']['observations']
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 for file in list(out.glob('*.json'))+list(out.glob('*.txt'))+list(out.glob('*.npz'))+[Path(__file__),H/'sparse_stereo.py',H/'stereo_matcher.py',H/'cpu-setup.json']:
  task.upload_artifact(file.name,artifact_object=str(file),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='CPU probe error; preserved source/result')
 task.close()
