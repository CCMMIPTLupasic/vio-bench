"""Bounded official-model probes: resources and stereo agreement, never GT APE."""
import ast,csv,hashlib,json,os,resource,sys,threading,time,traceback
from pathlib import Path
import cv2,numpy as np,yaml,torch
from clearml import Task
H=Path(__file__).resolve().parent
model_name,case=sys.argv[1:3];attempt=os.environ.get('VIO_PROBE_ATTEMPT','')
root_name='learned'+('_'+attempt if attempt else '')
out=H/root_name/case/model_name;out.mkdir(parents=True,exist_ok=True)
(out/'probe-source.py').write_bytes(Path(__file__).read_bytes())
c=next(x for x in json.loads((H/'plan.json').read_text())['cases'] if x['key']==case)
task=Task.init(project_name='vio-bench',task_name=f'depth-research5h/{case}/{model_name}/probe{attempt}/20261204',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
task.add_tags(['depth-research-5h','learned-depth-probe','no-GT-inference','review-draft'])
(out/'task.json').write_text(json.dumps(dict(id=task.id)))
stop=threading.Event();device=[];own=[];foreign={}
def sample():
 import subprocess
 while not stop.is_set():
  try:
   device.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).splitlines()[0]))
   for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3).splitlines():
    pid,mem=line.split(',');pid=int(pid);mem=float(mem)
    if pid==os.getpid():own.append(mem)
    else:foreign[pid]=max(foreign.get(pid,0),mem)
  except Exception:pass
  stop.wait(.1)
t=threading.Thread(target=sample,daemon=True)
try:
 torch.set_num_threads(4);cv2.setNumThreads(2);torch.manual_seed(0);np.random.seed(0)
 root=Path(c['stereo_source']);cal=yaml.safe_load((root/'intrinsics.yaml').read_text())
 K=np.array([[cal['fx'],0,cal['cx']],[0,cal['fy'],cal['cy']],[0,0,1.]],float)
 baseline=cal['baseline_m'];grids={}
 for cam in ('cam0','cam1'):
  with (root/'mav0'/cam/'data.csv').open() as f:grids[cam]=[(int(r[0]),r[1]) for r in csv.reader(f) if r and not r[0].startswith('#')]
 assert [r[0] for r in grids['cam0']]==[r[0] for r in grids['cam1']]
 selected=np.unique(np.linspace(min(40,len(grids['cam0'])-1),len(grids['cam0'])-1,12).astype(int))
 reference=None;reference_rows=[]
 if os.environ.get('VIO_DEPTH_REFERENCE'):
  assert case=='m3ed' and attempt=='reference'
  reference=np.load(os.environ['VIO_DEPTH_REFERENCE']);selected=np.unique(reference['frame'])
 maps=None;originalK=K.copy()
 if case=='rosario':
  # Same explicit ray geometry used by the registered Rosario correction.
  declaration=next(n for n in ast.parse((H/'online_depth.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='ROSARIO_RIGHT_FROM_LEFT' for v in n.targets))
  ROSARIO_RIGHT_FROM_LEFT=np.asarray(ast.literal_eval(declaration.value.args[0]))
  size=(int(cal['width']),int(cal['height']));R=np.ascontiguousarray(ROSARIO_RIGHT_FROM_LEFT[:,:3]);tr=np.ascontiguousarray(ROSARIO_RIGHT_FROM_LEFT[:,3]).reshape(3,1)
  r0,r1,p0,p1,_,_,_=cv2.stereoRectify(K,np.zeros(5),K,np.zeros(5),size,R,tr,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
  maps=[cv2.initUndistortRectifyMap(K,np.zeros(5),r,p[:3,:3],size,cv2.CV_32FC1) for r,p in ((r0,p0),(r1,p1))]
  K=p0[:3,:3];baseline=abs(p1[0,3]/p1[0,0])
 weights=H/'depth-models'/('ffs-23-36-37' if model_name=='ffs' else 'unidepth-vits')
 checkpoint=weights/('model_best_bp2_serialize.pth' if model_name=='ffs' else 'model.safetensors')
 sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 setup=dict(case=case,model=model_name,source=str(root),sample_indices=selected.tolist(),checkpoint_sha256=sha,checkpoint_bytes=checkpoint.stat().st_size,K=K.tolist(),baseline_m=float(baseline),rosario_second_rectification=maps is not None,geometry='M3ED neural raw disparity, no empirical+1.5px correction',precision='FFS fp16 AMP; UniDepth native infer',scope='Model-only feasibility, no trajectory APE or E2E realtime claim; sparse matching is image evidence, not GT',deadline=json.loads((H/'grant.json').read_text())['deadline_unix'],source_commits=dict(ffs='476f4249561f7c79ca707326954f9255643412a6',unidepth='8d8cfe4c7ee15297099983607febf0d4f32eb3d6'))
 setup['probe_source_sha256']=hashlib.sha256((out/'probe-source.py').read_bytes()).hexdigest()
 if reference is not None:setup.update(scope='Offline selected-window depth diagnostic against GT multiview triangulation; no GT supplied to NN or odometry, no trajectory APE claim',reference_sha256=hashlib.sha256(Path(os.environ['VIO_DEPTH_REFERENCE']).read_bytes()).hexdigest())
 task.connect(setup);(out/'setup.json').write_text(json.dumps(setup,indent=2))
 t.start();load_clock=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 if model_name=='ffs':
  sys.path.insert(0,str(H/'ffs'))
  from core.utils.utils import InputPadder
  model=torch.load(checkpoint,map_location='cpu',weights_only=False).cuda().eval();model.args.valid_iters=8;model.args.max_disp=192
 else:
  sys.path.insert(0,str(H/'unidepth-src'))
  from unidepth.models import UniDepthV2
  model=UniDepthV2.from_pretrained(str(weights),local_files_only=True).cuda().eval()
 torch.cuda.synchronize();load_s=time.perf_counter()-load_clock
 from stereo_core import temporal,match_sparse
 rows=[];latencies=[]
 for index in selected:
  if time.time()>setup['deadline']-900:raise TimeoutError('User research deadline')
  images=[cv2.imread(str(root/'mav0'/cam/'data'/grids[cam][index][1]),cv2.IMREAD_COLOR) for cam in ('cam0','cam1')]
  if any(im is None for im in images):raise OSError('Missing stereo images')
  images=[cv2.cvtColor(im,cv2.COLOR_BGR2RGB) for im in images]
  if maps is not None:images=[cv2.remap(im,*mp,cv2.INTER_LINEAR) for im,mp in zip(images,maps)]
  repeats=[];confidence=None
  for repeat in range(3):
   torch.cuda.synchronize();start=time.perf_counter()
   with torch.inference_mode():
    if model_name=='ffs':
     tensors=[torch.as_tensor(im.copy(),device='cuda').permute(2,0,1)[None].float() for im in images]
     padder=InputPadder(tensors[0].shape,divis_by=32,force_square=False);a,b=padder.pad(*tensors)
     with torch.amp.autocast('cuda',dtype=torch.float16):pred=model.forward(a,b,iters=8,test_mode=True,optimize_build_volume='pytorch1')
     disparity=padder.unpad(pred.float()).cpu().numpy().reshape(images[0].shape[:2])
     with np.errstate(divide='ignore',invalid='ignore'):depth=(K[0,0]*baseline/disparity).astype(np.float32)
    else:
     rgb=torch.from_numpy(images[0].copy()).permute(2,0,1).to('cuda');intrinsics=torch.as_tensor(K,dtype=torch.float32,device='cuda')
     prediction=model.infer(rgb,intrinsics)
     depth=prediction['depth'].float().cpu().numpy().squeeze()
     if 'confidence' in prediction:confidence=prediction['confidence'].float().cpu().numpy().squeeze()
     disparity=K[0,0]*baseline/depth
   torch.cuda.synchronize();elapsed=time.perf_counter()-start;repeats.append(elapsed)
  latencies.extend(repeats[1:])
  left,right=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
  points,_=temporal(left,left,selection='grid',max_corners=240);sparse=match_sparse(left,right,points)
  good=np.isfinite(sparse)&(sparse>2)&(sparse<96);uv=np.rint(points[good]).astype(int)
  ds=sparse[good];dn=disparity[uv[:,1],uv[:,0]]
  ok=np.isfinite(dn)&(dn>0);dn=dn[ok];ds=ds[ok]
  row=dict(frame=int(index),timestamp_s=grids['cam0'][index][0]*1e-9,shape=list(depth.shape),inference_repeats_s=repeats,finite_positive_depth_fraction=float(np.mean(np.isfinite(depth)&(depth>0))),depth_p10_p50_p90_m=np.nanpercentile(depth[np.isfinite(depth)&(depth>0)],[10,50,90]).tolist(),sparse_points=int(len(ds)),median_absolute_disparity_difference_px=float(np.median(np.abs(dn-ds))) if len(ds) else None,median_depth_ratio_to_sparse_raw=float(np.median(ds/dn)) if len(ds) else None,median_depth_ratio_to_sparse_plus1p5=float(np.median((ds+1.5)/dn)) if len(ds) and case=='m3ed' else None,sparse_scope='ZNCC uniqueness-gated image matches; not ground truth or calibrated accuracy')
  if confidence is not None:row['confidence_p10_p50_p90']=np.percentile(confidence,[10,50,90]).tolist()
  if reference is not None:
   ids=np.flatnonzero(reference['frame']==index);uv=np.rint(reference['xy'][ids]).astype(int)
   values=depth[uv[:,1],uv[:,0]];conf=confidence[uv[:,1],uv[:,0]] if confidence is not None else np.full(len(ids),np.nan)
   reference_rows.extend([dict(observation=int(i),frame=int(index),predicted_depth_m=float(v),predicted_error_rank=float(e) if np.isfinite(e) else None) for i,v,e in zip(ids,values,conf)])
   (out/'reference_predictions.json').write_text(json.dumps(reference_rows))
  rows.append(row);(out/'frames.json').write_text(json.dumps(rows,indent=2))
  if int(index) in (int(selected[0]),int(selected[len(selected)//2]),int(selected[-1])):
   np.savez_compressed(out/f'frame_{index:06d}.npz',rgb=images[0],right=images[1],depth=depth.astype(np.float16),disparity=disparity.astype(np.float16),sparse_xy=points[good][ok],sparse_disparity=ds,K=K,confidence=confidence.astype(np.float16) if confidence is not None else np.array([]))
 stop.set();t.join(4)
 result=dict(status='done',case=case,model=model_name,task_id=task.id,frames=len(rows),model_load_s=load_s,first_inference_s=rows[0]['inference_repeats_s'][0],warm_p50_s=float(np.median(latencies)),warm_p95_s=float(np.percentile(latencies,95)),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,device_peak_MiB=max(device) if device else None,own_process_GPU_peak_MiB=max(own) if own else None,foreign_compute_pids_seen=foreign,CPU_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,scope=setup['scope'])
 (out/'result.json').write_text(json.dumps(result,indent=2))
 for k in ('warm_p50_s','warm_p95_s','peak_allocated_MiB','peak_reserved_MiB'):task.get_logger().report_single_value(k,result[k])
except BaseException:
 (out/'error.txt').write_text(traceback.format_exc());raise
finally:
 stop.set()
 if t.is_alive():t.join(4)
 for f in out.iterdir():
  if f.is_file():task.upload_artifact(f.name,artifact_object=str(f),wait_on_upload=True)
 task.upload_artifact('source',artifact_object=str(Path(__file__)),wait_on_upload=True)
 for name in ('ffs/core/distill_block.py','unidepth-src/unidepth/utils/visualization.py'):
  task.upload_artifact('source-adaptation-'+Path(name).name,artifact_object=str(H/name),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='see preserved error')
 task.close()
