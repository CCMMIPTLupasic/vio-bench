"""Same-GT paired evaluation of the renewed stage and initialization sensitivity."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205';OLD=R/'results/depth-research-5h-20261204'
def rmse(a,b):
 x=a-a.mean(0);y=b-b.mean(0);u,_,v=np.linalg.svd(x.T@y);Q=u@np.diag([1,1,np.linalg.det(u@v)])@v
 return float(np.sqrt(np.mean(np.sum((x@Q-y)**2,axis=1))))
def matches(folder):
 return np.loadtxt(folder/'gyro_online/heading/matched_position_eval.txt',ndmin=2)[:,:7]
def build():
 expected=[(c,p) for c in ('park','garden') for p in ('metric_consensus','point_budget','birth_only')]
 results=[]
 for path in (D/'gpu/jobs').glob('*/*/full/result.json'):
  r=json.loads(path.read_text());s=json.loads(path.parent.parent.joinpath('setup.json').read_text());m=r['methods']['heading']
  results.append(dict(case=r['case'],variant=r['variant'],family=s['family'],seed=s['initialization_seed'],APE_native_m=m['common_gt_ape_se3_m'],GT_native=m['common_gt_used'],GT_total=m['common_gt_total'],input_frames=r['processed_frames'],emitted_frames=r['gyro_summary']['emitted_frames'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],p50_s=r['frame_p50_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'],contention=r['GPU_compute_contention'],task_id=r['task_id'],source=str(path.relative_to(R))))
 pairs=[]
 for seed in (0,1,2):
  folders=[OLD/'gpu/jobs/terrasentia'/f/'full' if seed==0 else D/'gpu/jobs/terrasentia'/f'{f}_seed{seed}'/'full' for f in ('all','mono_raw')]
  if seed:
   folders=[f.parent.with_name(f.parent.name+'_retry')/'full' if not (f/'result.json').exists() else f for f in folders]
  if all((f/'result.json').exists() for f in folders):pairs.append((seed,folders))
 sensitivity=[]
 if pairs:
  loaded={(seed,i):matches(f) for seed,fs in pairs for i,f in enumerate(fs)}
  support=None
  for a in loaded.values():
   keys=set(np.round(a[:,0],6));support=keys if support is None else support&keys
  times=np.array(sorted(support));truth=None;metrics={}
  for key,a in loaded.items():
   lookup={t:i for i,t in enumerate(np.round(a[:,0],6))};rows=a[[lookup[t] for t in times]]
   if truth is None:truth=rows[:,4:7]
   np.testing.assert_allclose(rows[:,4:7],truth,rtol=0,atol=1e-8);metrics[key]=rmse(rows[:,1:4],truth)
  for seed,_ in pairs:
   baseline,neural=metrics[seed,0],metrics[seed,1]
   sensitivity.append(dict(seed=seed,GT=len(times),baseline_APE_m=baseline,neural_APE_m=neural,relative_reduction=1-neural/baseline))
 primary=[r for r in results if (r['case'],r['variant']) in expected]
 complete=D/'stage-complete.json'
 overall=json.loads((OLD/'analysis.json').read_text());comparison=[]
 for case,pair in overall['paired'].items():
  values=pair['APE_SE3_m'];base=values['all'];oldbest=min(values[k] for k in ('all','drop','late'))
  for family in ('metric_consensus','point_budget','birth_only'):
   if family in values:comparison.append(dict(case=case,family=family,GT=pair['GT'],APE_m=values[family],baseline_m=base,previous_best_m=oldbest,ratio_to_baseline=values[family]/base,ratio_to_previous_best=values[family]/oldbest))
 a=dict(primary_completed=len(primary),primary_expected=len(expected),missing=[dict(case=c,variant=p) for c,p in expected if not any(r['case']==c and r['variant']==p for r in primary)],full_results=results,smokes=len(list((D/'gpu/jobs').glob('*/*/smoke/result.json'))),policy_comparison=comparison,sensitivity=sensitivity,source_stage_complete=json.loads(complete.read_text()) if complete.exists() else None,grant=json.loads((D/'grant.json').read_text()),errors=[str(p.relative_to(R)) for p in (D/'gpu').rglob('error.txt')])
 optional=D/'optional-complete.json';a['optional_complete']=json.loads(optional.read_text()) if optional.exists() else None
 retry=D/'retry-complete.json';a['retry_complete']=json.loads(retry.read_text()) if retry.exists() else None
 (D/'analysis.json').write_text(json.dumps(a,indent=2));return a
if __name__=='__main__':
 a=build();print(json.dumps(dict(primary=a['primary_completed'],full=len(a['full_results']),smokes=a['smokes'],sensitivity=a['sensitivity']),indent=2))
