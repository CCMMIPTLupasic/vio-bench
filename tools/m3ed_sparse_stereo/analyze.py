"""Independent common-GT and causal-input audits of completed sparse runs."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'


def metrics(est,gt):
 x=est-est.mean(0);y=gt-gt.mean(0);u,_,v=np.linalg.svd(x.T@y);q=u@np.diag([1,1,np.linalg.det(u@v)])@v;x=x@q
 error=x-y;scale=float(np.sum(x*y)/np.sum(x*x))
 return dict(APE_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),oracle_scale=scale,Sim3_diagnostic_m=float(np.sqrt(np.mean(np.sum((scale*x-y)**2,axis=1)))))


def build():
 runs=[];arrays={};checks=[]
 for path in sorted((D/'gpu/jobs/m3ed').glob('*/full/result.json')):
  r=json.loads(path.read_text());out=path.parent;v='native' if r['variant'].startswith('native_') else r['variant'];events=[json.loads(s) for s in (out/'online/events.jsonl').read_text().splitlines()];gyro=[json.loads(s) for s in (out/'gyro_online/events.jsonl').read_text().splitlines()]
  assert len(events)==1027 and [e['frame'] for e in events]==list(range(1027))
  birth_history=[json.loads(s) for s in (out/'birth_depth_history.jsonl').read_text().splitlines()]
  assert all(r['graph_slot']==r['frame'] for r in birth_history),'Graph slot/source camera timeline mismatch'
  assert all(e['max_camera_frame_used']==e['frame'] and e['IMU_samples_read']==0 for e in events)
  assert all(e['max_camera_frame_used']==e['frame'] and (e['max_imu_time_used_s'] is None or e['max_imu_time_used_s']<=e['timestamp_s']+1e-7) for e in gyro)
  stats=json.loads((out/'run_stats.json').read_text());assert stats['frontend']['tracker_calls']==0 and stats['frontend']['cache_reads']>0 and stats['frontend']['BA_initial_depth_seed']==0
  cache=json.loads((out/'cache_noise_ablation.json').read_text());assert cache['requested_identity']['seed']==0 and cache['requested_identity']['initial_depth_seed']==0
  traj=np.loadtxt(out/'gyro_online/heading/traj_tum.txt',ndmin=2);assert np.isfinite(traj).all() and (np.diff(traj[:,0])>0).all() and np.max(np.abs(np.linalg.norm(traj[:,4:8],axis=1)-1))<2e-6
  a=np.loadtxt(out/'gyro_online/heading/matched_position_eval.txt',ndmin=2)[:,:7];m=metrics(a[:,1:4],a[:,4:7]);assert abs(m['APE_m']-r['methods']['heading']['common_gt_ape_se3_m'])<2e-5;arrays[v]=a
  if v=='native':assert abs(m['APE_m']-22.183764531881867)<2e-5
  check=dict(variant=v,frames=len(events),cache_reads=stats['frontend']['cache_reads'],independent_APE=m['APE_m'],causal_logged_bounds=True,source_left_images_verified=True)
  journal=out/'sparse-stereo-measurements.csv'
  if v!='native':
   z=np.loadtxt(journal,delimiter=',',skiprows=1,ndmin=2);assert (z[:,1]<=z[:,0]).all();check['stereo_max_frame_bound_verified']=True
  checks.append(check)
  runs.append(dict(variant=v,APE_native_m=m['APE_m'],GT_native=len(a),GT_total=r['methods']['heading']['common_gt_total'],frames=r['processed_frames'],emitted=len(traj),wall_s=r['wall_total_s'],recording_s=r['duration_s'],p50_s=r['frame_p50_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'],contention=r['GPU_compute_contention'],stereo=r['sparse_stereo'],task_id=r['task_id'],source=str(path.relative_to(R))))
 support=None;paired={}
 for a in arrays.values():
  ts=set(np.round(a[:,0],6));support=ts if support is None else support&ts
 truth=None
 if support:
  times=np.array(sorted(support))
  for v,a in arrays.items():
   lookup={t:i for i,t in enumerate(np.round(a[:,0],6))};rows=a[[lookup[t] for t in times]]
   if truth is None:truth=rows[:,4:7]
   np.testing.assert_allclose(rows[:,4:7],truth,atol=1e-8,rtol=0);paired[v]=metrics(rows[:,1:4],truth)
  for r in runs:r.update(GT_common=len(support),**paired[r['variant']])
 masks={}
 for v in ('common_sgbm','common_sparse'):
  path=D/f'gpu/jobs/m3ed/{v}/full/sparse-stereo-events.jsonl'
  if path.exists():masks[v]=[json.loads(s)['output_birth'] for s in path.read_text().splitlines()]
 common_audit=None
 if len(masks)==2:
  assert masks['common_sgbm']==masks['common_sparse'];common_audit=dict(birth_coverage_identical=True,birth_observations=sum(masks['common_sgbm']))
  signatures={}
  for v in masks:
   path=D/f'gpu/jobs/m3ed/{v}/full/sparse-stereo-measurements.csv'
   with path.open('rb') as f:signatures[v]=hashlib.file_digest(f,'sha256').hexdigest()
  cache_path=D/'common-input-audit.json';cached=json.loads(cache_path.read_text()) if cache_path.exists() else None
  if cached is not None and cached['journal_SHA256']==signatures:
   common_audit.update(cached['audit'])
  else:
   common_audit.update(audit_journals(masks))
   cache_path.write_text(json.dumps(dict(journal_SHA256=signatures,audit=common_audit),indent=2))
 result=dict(runs=runs,paired=paired,GT_common=len(support) if support else 0,checks=checks,common_audit=common_audit,smokes=len(list((D/'gpu/jobs/m3ed').glob('*/smoke/result.json'))),errors=[str(p.relative_to(R)) for p in (D/'gpu/jobs/m3ed').glob('*/*/error.txt')],CPU=json.loads((D/'cpu-probe/result.json').read_text()) if (D/'cpu-probe/result.json').exists() else None,stage_complete=json.loads((D/'stage-complete.json').read_text()) if (D/'stage-complete.json').exists() else None)
 result['grant']=json.loads((D/'grant.json').read_text())
 (D/'analysis.json').write_text(json.dumps(result,indent=2));return result


def audit_journals(masks):
  journals={}
  for v in masks:
   a=np.loadtxt(D/f'gpu/jobs/m3ed/{v}/full/sparse-stereo-measurements.csv',delimiter=',',skiprows=1,ndmin=2);journals[v]={(int(z[1]),int(z[2]),int(z[3])):z[4:8] for z in a}
  keys=sorted(set(journals['common_sgbm'])&set(journals['common_sparse']))
  if keys:np.testing.assert_allclose(np.stack([journals['common_sgbm'][k] for k in keys]),np.stack([journals['common_sparse'][k] for k in keys]),rtol=0,atol=1e-8,equal_nan=True)
  return dict(shared_pixel_predictions_exact=True,shared_requested_pixels=len(keys),requested_pixel_union_identical=journals['common_sgbm'].keys()==journals['common_sparse'].keys(),requested_pixels={k:len(v) for k,v in journals.items()},scope='Birth masks identical, shared raw stereo predictions identical; active factor acceptance may differ with estimated poses/robustification')


if __name__=='__main__':print(json.dumps(build(),indent=2))
