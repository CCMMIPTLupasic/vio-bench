"""CPU measurement audit of existing CT3 query/track caches and BA snapshots."""
import argparse,os,json,sys,time,traceback,hashlib
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[2]

def distribution(x):
 import numpy as np
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
 return dict(n=int(x.size),median=float(np.median(x)),p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9))) if x.size else dict(n=0)

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['rosario','m3ed'],required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only')
 if hasattr(os,'sched_setaffinity'):
  c=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,c[6:8] if len(c)>8 else c[:2])
 a.out.mkdir(parents=True,exist_ok=True)
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/transfer_geometry_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);task.add_tags(['cpu-only','HIG-115','transfer-diagnosis','frozen-measurements','review-draft']);(a.out/'clearml_task_id.txt').write_text(task.id)
 setup=dict(kg_exp_id=f'exp/leapvo-transfer-geometry-20261107-{a.dataset}',dataset=a.dataset,GPU=False,method='Eight stratified saved CT3 windows per variant: gradient queries, SP queries, SP stride6. Query support, adjacent displacement, visibility, SGBM/LR validity, texture and retained-frame physical timing. Frozen Schur systems on existing SP BA windows.',scope='No inference or feature filtering rerun; visibility is model measurement, LR is internal consistency not GT depth; image upper20% is geometric region, not semantic sky',sample='8 windows per variant after frame32, spatial/depth statistics repeated/correlated; no independent confidence claim',limits='CPU2 max1200s; no GPU or new dataset',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());task.connect(setup);(a.out/'setup.json').write_text(json.dumps(setup,indent=2));error=None;start=time.monotonic()
 try:
  import numpy as np,cv2,yaml
  from ba_audit import normal_system,solve_system
  from depth_policy import stereo_matcher,left_right_gate
  cv2.setNumThreads(1);prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/a.dataset/('sequence03' if a.dataset=='rosario' else 'tree_tunnel');I=yaml.safe_load((prep/'intrinsics.yaml').read_text());fB=I['fx']*I['baseline_m'];nd=int(np.clip(np.ceil(fB/.3/16)*16,64,128));lm=stereo_matcher(cv2,nd);rm=stereo_matcher(cv2,nd,True)
  rows=[r.split(',') for r in (prep/'mav0/cam0/data.csv').read_text().splitlines() if r and not r.startswith('#')]
  @lru_cache(maxsize=16)
  def image_maps(raw):
   name=rows[raw][1];l=cv2.imread(str(prep/'mav0/cam0/data'/name),0);r=cv2.imread(str(prep/'mav0/cam1/data'/name),0);dl=lm.compute(l,r).astype(np.float32)/16;dr=rm.compute(r,l).astype(np.float32)/16;gate,_=left_right_gate(dl,dr,nd);eig=cv2.cornerMinEigenVal(l.astype(np.float32)/255,blockSize=7,ksize=3);return dl,gate,eig
  def at_points(frame,xy):
   disp,lr,eig=image_maps(int(frame));uv=np.rint(xy).astype(int);uv[:,0]=np.clip(uv[:,0],0,I['width']-1);uv[:,1]=np.clip(uv[:,1],0,I['height']-1);return disp[uv[:,1],uv[:,0]],lr[uv[:,1],uv[:,0]],eig[uv[:,1],uv[:,0]]
  variants=[]
  for label,work,var,stride in [('ct3_gradient','runs-detba','cotracker_original',1),('ct3_sp','runs-detba','cotracker_superpoint',1),('ct3_sp_stride6','runs-cadence6','cotracker_superpoint',2)]:
   run=a.assets/work/a.dataset/'full'/var;est=np.loadtxt(run/'traj_tum.txt');cache=[f for f in sorted((run/'track_cache').glob('frame_*.npz')) if int(f.stem.split('_')[-1])>=32];selected=[cache[k] for k in np.linspace(0,len(cache)-1,8,dtype=int)];windows=[]
   for f in selected:
    z=np.load(f);q=z['queries'][0];co=z['tracks'][0];vis=z['visibility'][0]>0;fid=int(f.stem.split('_')[-1]);T=co.shape[0];first=fid-T;valid=np.zeros(len(q),bool);disps=np.full(len(q),np.nan);lr=np.zeros(len(q),bool);texture=np.full(len(q),np.nan);occupancy=[]
    for qt in np.unique(q[:,0]).astype(int):
     ids=np.flatnonzero(q[:,0]==qt);frame=first+qt;qp=np.load(run/'query_points'/f'frame_{frame:06d}.npz');vv=qp['valid'][ids%100];valid[ids]=vv
     if vv.any():
      xy=q[ids[vv],1:];np.testing.assert_allclose(xy,qp['xy'][ids[vv]%100],atol=1e-4);d,ll,ee=at_points(frame*stride,xy);disps[ids[vv]]=d;lr[ids[vv]]=ll;texture[ids[vv]]=ee
      cells=np.floor(xy/np.array([I['width'],I['height']])*10).astype(int);occupancy.append(len(np.unique(cells,axis=0)))
    ok=vis[:,valid];pair=ok[1:]&ok[:-1];flow=np.linalg.norm(np.diff(co[:,valid],axis=0),axis=2);d=disps[valid];good=np.isfinite(d)&(d>2)&(d<fB/.3);depth=fB/d[good]
    qv=q[valid,1:];sf=np.clip(first+q[:,0].astype(int),0,len(est)-1);movement=np.linalg.norm(np.diff(est[:,1:4],axis=0),axis=1)
    w=dict(prediction_frame=fid,t_s=float(est[min(fid-1,len(est)-1),0]-est[0,0]),actual_queries=int(valid.sum()),query_slots=len(q),real_query_fraction=float(valid.mean()),visible_fraction=float(ok.mean()),adjacent_visible_fraction=float(pair.mean()),adjacent_flow_px=distribution(flow[pair]),fraction_adjacent_flow_over16px=float((flow[pair]>16).mean()) if pair.any() else None,source_disparity_px=distribution(d[good]),source_depth_m=distribution(depth),depth_valid_fraction=float(good.mean()),LR_pass_given_valid_depth=float(lr[valid][good].mean()) if good.any() else None,upper20_query_fraction=float((qv[:,1]<I['height']*.2).mean()),query_grid_occupied_cells=distribution(occupancy),query_corner_eigen=distribution(texture[valid]),relative_depth_sigma_proxy=distribution(.5/d[good]),selected_frame_dt_s=float(np.median(np.diff(est[:,0]))),window_span_s=float(est[min(fid-1,len(est)-1),0]-est[max(0,first),0]),estimated_motion_per_frame_m=distribution(movement[max(0,first):min(fid,len(movement))]))
    windows.append(w)
   metric=json.loads((run/'metrics.json').read_text());summary={}
   for k in ('real_query_fraction','visible_fraction','adjacent_visible_fraction','depth_valid_fraction','LR_pass_given_valid_depth','upper20_query_fraction','window_span_s','selected_frame_dt_s','fraction_adjacent_flow_over16px'):
    summary[k]=distribution([w[k] for w in windows if w[k] is not None])
   for k in ('adjacent_flow_px','source_disparity_px','source_depth_m','relative_depth_sigma_proxy','query_grid_occupied_cells','query_corner_eigen','estimated_motion_per_frame_m'):summary[k+'_window_medians']=distribution([w[k]['median'] for w in windows if w[k]['n']])
   variants.append(dict(variant=label,source_task=(run/'clearml_task_id.txt').read_text().strip(),metrics=metric,windows=windows,summary=summary,trajectory_sha256=hashlib.sha256((run/'traj_tum.txt').read_bytes()).hexdigest()));print('GEOMETRY_VARIANT_DONE',a.dataset,label,flush=True)
  snapshots=[];run=a.assets/'runs-detba'/a.dataset/'full/cotracker_superpoint'
  for f in sorted((run/'ba_audit').glob('*.npz')):
   s=np.load(f);q=normal_system(s);sol=solve_system(q);delta=float(np.max(np.abs(sol['delta_pose']-s['delta_pose_gpu'])));assert np.allclose(sol['delta_pose'],s['delta_pose_gpu'],rtol=.005,atol=1e-5)
   dw=s['depth_prior_weight'];pid=s['point_ids'];kk=np.searchsorted(pid,s['kk']);visc=np.bincount(kk,weights=np.sum(s['effective_weights']*s['Jz'].reshape(-1,2)**2,axis=1),minlength=len(pid));anchor=dw/(dw+visc+1e-20);active=dw>0;disp=s['depth_prior']*fB;opt=s['point_uvrho'][:,2]*fB;weights=s['effective_weights'].sum(1);positive=weights>0
   ev=np.linalg.eigvalsh((q['S']+q['S'].T)*.5);C=q['C'];u=s['point_uvrho'][:,:2]
   snapshots.append(dict(frame=int(s['frame']),cpu_gpu_delta_max_abs=delta,points=len(pid),active_depth_priors=int(active.sum()),depth_prior_fraction=float(active.mean()),depth_information_fraction=distribution(anchor[active]),prior_disparity_px=distribution(disp[active]),optimized_minus_prior_px=distribution((opt-disp)[active]),upper20_visual_weight_share=float(weights[positive&(s['targets'][:,1]<I['height']*.2)].sum()/max(weights.sum(),1e-20)),schur_positive_eigenvalues=distribution(ev[ev>1e-8]),schur_min_eigenvalue=float(ev.min()),schur_trace=float(np.trace(q['S'])),translation_trace=float(np.diag(q['S']).reshape(-1,6)[:,:3].sum()),rotation_trace=float(np.diag(q['S']).reshape(-1,6)[:,3:].sum()),conditional_diagonal_units='translation/rotation traces have different units; not directly comparable'))
  result=dict(dataset=a.dataset,intrinsics=I,variants=variants,BA_snapshots=snapshots,wall_s=time.monotonic()-start,torch_imported='torch' in sys.modules,limitations=['Eight windows are stratified descriptive samples, not independent trials','SGBM/LR and texture are proxies, no GT depth or semantic sky','BA local Schur/eigenvalues depend on coordinate scale and conditional past poses; no global accuracy guarantee','Cadence changes physical window and fresh query/track samples, not just compute cost'])
  assert not result['torch_imported'];(a.out/'analysis.json').write_text(json.dumps(result,indent=2));task.get_logger().report_single_value('CPU_wall_s',result['wall_s']);print('GEOMETRY_DONE',a.dataset,result['wall_s'],flush=True)
 except BaseException as e:error=e;(a.out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 finally:
  for f in list(a.out.iterdir())+[Path(__file__),ROOT/'methods/leapvo/depth_policy.py',ROOT/'methods/leapvo/ba_audit.py']:
   if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
  task.flush(wait_for_uploads=True);tid=task.id;task.close()
  if error:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(error)[:150])
 if error:raise error

if __name__=='__main__':main()
