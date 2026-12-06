"""Independent emitted-stream, factorial and sameGT audits from collected outputs."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'


def rmse(est,gt):
 x=est-est.mean(0);y=gt-gt.mean(0);u,_,v=np.linalg.svd(x.T@y);q=u@np.diag([1,1,np.linalg.det(u@v)])@v
 return float(np.sqrt(np.mean(np.sum((x@q-y)**2,axis=1))))


def components(est,gt):
 x=est-est.mean(0);y=gt-gt.mean(0);u,_,v=np.linalg.svd(x.T@y);q=u@np.diag([1,1,np.linalg.det(u@v)])@v;x=x@q
 error=x-y;scale=float(np.sum(x*y)/np.sum(x*x));scaled=scale*x-y
 mse=float(np.mean(np.sum(error**2,axis=1)));scaled_mse=float(np.mean(np.sum(scaled**2,axis=1)))
 return dict(RMSE_reference_XY_m=float(np.sqrt(np.mean(np.sum(error[:,:2]**2,axis=1)))),RMSE_reference_Z_m=float(np.sqrt(np.mean(error[:,2]**2))),scale_oracle_diagnostic=scale,APE_Sim3_diagnostic_m=float(np.sqrt(scaled_mse)),MSE_removable_by_single_scale_diagnostic=max(0.,1-scaled_mse/mse))


def build():
 runs=[];arrays={};packets={};checks=[]
 for path in sorted((D/'gpu/jobs').glob('*/*/full/result.json')):
  r=json.loads(path.read_text());out=path.parent;s=json.loads(out.parent.joinpath('setup.json').read_text());m=r['methods']['heading']
  events=[json.loads(line) for line in (out/'online/events.jsonl').read_text().splitlines()];gyro=[json.loads(line) for line in (out/'gyro_online/events.jsonl').read_text().splitlines()]
  assert len(events)==r['processed_frames'];assert [e['frame'] for e in events]==list(range(len(events)))
  assert all(e['max_camera_frame_used']==e['frame'] and e['IMU_samples_read']==0 for e in events)
  assert all(e['max_camera_frame_used']==e['frame'] and (e['max_imu_time_used_s'] is None or e['max_imu_time_used_s']<=e['timestamp_s']+1e-7) for e in gyro)
  stats=json.loads((out/'run_stats.json').read_text());assert stats['frontend']['tracker_calls']==0 and stats['frontend']['cache_reads']>0;assert stats['frontend']['BA_initial_depth_seed']==s['initialization_seed']
  cache=json.loads((out/'cache_noise_ablation.json').read_text());assert cache['requested_identity']['seed']==0 and cache['requested_identity']['initial_depth_seed']==0
  traj=np.loadtxt(out/'gyro_online/heading/traj_tum.txt',ndmin=2);assert np.isfinite(traj).all() and (np.diff(traj[:,0])>0).all();assert np.max(np.abs(np.linalg.norm(traj[:,4:8],axis=1)-1))<2e-6
  a=np.loadtxt(out/'gyro_online/heading/matched_position_eval.txt',ndmin=2)[:,:7];ape=rmse(a[:,1:4],a[:,4:7]);assert abs(ape-m['common_gt_ape_se3_m'])<2e-5
  key=(r['case'],r['variant']);arrays[key]=a
  rows=[json.loads(line) for line in (out/'birth_depth_history.jsonl').read_text().splitlines()]
  check=dict(case=r['case'],variant=r['variant'],frames=len(events),APE_independent_m=ape,causal_logged_bounds=True,cache_reads=stats['frontend']['cache_reads'])
  if s['family']=='native':
   reference=R/'results/depth-research-5h-20261204/gpu/jobs'/r['case']/'all/full/result.json'
   if r['case']=='terrasentia' and s['initialization_seed']==1:reference=R/'results/depth-research-2h-20261205/gpu/jobs/terrasentia/all_seed1_retry/full/result.json'
   old=json.loads(reference.read_text())['methods']['heading']['common_gt_ape_se3_m'];difference=ape-old
   assert abs(difference)<2e-5,('Native control did not reproduce frozen reference',key,difference)
   check.update(archived_control_APE_m=old,control_difference_m=difference,control_reproduced=True)
  if s['family']=='mono_both':
   reference=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia/mono_raw/full/result.json'
   if s['initialization_seed']==1:reference=R/'results/depth-research-2h-20261205/gpu/jobs/terrasentia/mono_raw_seed1_retry/full/result.json'
   old=json.loads(reference.read_text())['methods']['heading']['common_gt_ape_se3_m'];difference=ape-old
   assert abs(difference)<2e-5,('Both-mode instrumentation changed the archived method',key,difference)
   check.update(archived_both_APE_m=old,both_difference_m=difference,both_reproduced=True)
  if r['variant'].startswith('mono_'):
   packet=np.load(out/'neural-birth-packet.npz');assert np.array_equal(packet['frame'],np.arange(len(events)));packets[r['variant']]={k:packet[k] for k in packet.files}
   count=0
   for audit in out.glob('factorial-audit-*.npz'):
    z=np.load(audit);nn=z['neural'].astype(bool);I=bool(z['I']);P=bool(z['P'])
    expected=z['prior'][nn,None,None] if I else z['initial'][nn];np.testing.assert_array_equal(z['patches'][nn],expected)
    assert (z['weights'][nn]>0).all() if P else (z['weights'][nn]==0).all()
    count+=1
   assert count>0;check['factorial_snapshots_checked']=count
  row=dict(case=r['case'],variant=r['variant'],family=s['family'],seed=s['initialization_seed'],APE_native_m=ape,GT_native=len(a),GT_total=m['common_gt_total'],input_frames=r['processed_frames'],emitted_frames=len(traj),wall_s=r['wall_total_s'],recording_s=r['duration_s'],p50_s=r['frame_p50_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'],contention=r['GPU_compute_contention'],task_id=r['task_id'],birth_points=sum(x['birth_depth_points'] for x in rows),valid_queries=sum(x['valid_queries'] for x in rows),factorial=r.get('factorial'),source=str(path.relative_to(R)))
  hist=out/'depth_gate_history.jsonl'
  if hist.exists():
   history=[json.loads(line) for line in hist.read_text().splitlines()]
   row['native_target_rows_median']=float(np.median([v['accepted_rows'] for v in history])) if history else None
  runs.append(row);checks.append(check)
 paired={}
 for case in ('m3ed','terrasentia'):
  selected={k:a for k,a in arrays.items() if k[0]==case}
  if not selected:continue
  support=None
  for a in selected.values():
   ts=set(np.round(a[:,0],6));support=ts if support is None else support&ts
  times=np.array(sorted(support));truth=None;values={};details={}
  for key,a in selected.items():
   lookup={t:i for i,t in enumerate(np.round(a[:,0],6))};rows=a[[lookup[t] for t in times]]
   if truth is None:truth=rows[:,4:7]
   np.testing.assert_allclose(rows[:,4:7],truth,atol=1e-8,rtol=0);values[key[1]]=rmse(rows[:,1:4],truth)
   details[key[1]]=components(rows[:,1:4],truth)
  paired[case]=dict(GT=len(times),APE_m=values,protocol='OnecommonGTintersection across every completed variant/seed; oneglobalSE3scale1 per trajectory')
  for row in runs:
   if row['case']==case:row.update(GT_common=len(times),APE_common_m=values[row['variant']],diagnostic=details[row['variant']])
 packet_checks=[]
 for seed in (0,1):
  available=[v for v in packets if v.endswith(f'_s{seed}')]
  if len(available)<2:continue
  base=packets[available[0]]
  for variant in available[1:]:
   other=packets[variant];np.testing.assert_array_equal(base['frame'],other['frame']);np.testing.assert_array_equal(base['neural'],other['neural'])
   rho=float(np.max(np.abs(base['rho']-other['rho'])));rel=float(np.max(np.abs(base['weight']-other['weight'])/np.maximum(np.abs(base['weight']),1e-12)))
   assert rho<1e-6 and rel<1e-5,(variant,rho,rel)
   packet_checks.append(dict(seed=seed,first=available[0],second=variant,rho_max_absolute_difference=rho,precision_max_relative_difference=rel,same_neural_mask=True))
 expected=[('m3ed',v) for v in ('native','range_only','geometry_first')]+[('terrasentia',v+'_s0') for v in ('native','mono_both','mono_init','mono_prior')]
 audits=D/'gpu/input-audit.json';complete=D/'stage-complete.json'
 result=dict(runs=runs,paired=paired,primary_completed=sum((r['case'],r['variant']) in expected for r in runs),primary_expected=7,missing_primary=[dict(case=c,variant=v) for c,v in expected if not any(r['case']==c and r['variant']==v for r in runs)],smokes=len(list((D/'gpu/jobs').glob('*/*/smoke/result.json'))),errors=[str(p.relative_to(R)) for p in (D/'gpu/jobs').glob('*/*/*/error.txt')],packet_checks=packet_checks,checks=checks,input_audit=json.loads(audits.read_text()) if audits.exists() else None,stage_complete=json.loads(complete.read_text()) if complete.exists() else None,grant=json.loads((D/'grant.json').read_text()))
 (D/'analysis.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(build(),indent=2))
