"""Rebuild paired metrics and plots exclusively from collected artifacts."""
import json,os
from pathlib import Path
import numpy as np
from validate_live import validate,rigid_rmse
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
CASES=('m3ed','terrasentia','rosario','park','garden')
def matched(folder,case,method):
 base=folder/'gyro_online'/method
 p=base/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt')
 a=np.loadtxt(p,ndmin=2)
 assert np.isfinite(a[:,:7]).all() and len(set(np.round(a[:,0],6)))==len(a)
 return a[:,:7]
def build():
 records=[];paired={}
 for case in CASES:
  by_policy={}
  for policy in ('all','drop','late'):
   path=R/'results/depth-scale-trials-20261203/gpu/jobs'/case/policy/'full/result.json'
   if path.exists():by_policy[policy]=(path,True)
  for path in (D/'gpu/jobs'/case).glob('*/full/result.json'):
   r=json.loads(path.read_text());by_policy[r['variant'].removesuffix('_shared')]=(path,False)
  if case in ('park','garden'):
   for path in (R/'results/depth-research-2h-20261205/gpu/jobs'/case).glob('*/full/result.json'):
    r=json.loads(path.read_text())
    if r['variant'] in ('metric_consensus','point_budget','birth_only'):by_policy[r['variant']]=(path,False)
  if case=='m3ed':
   path=R/'results/depth-research-2h-20261205/gpu/jobs/m3ed/far_init/full/result.json'
   if path.exists():by_policy['far_init']=(path,False)
  entries=[]
  for policy,(path,archived) in by_policy.items():
   r=json.loads(path.read_text())
   for method in (('heading','heading_scaled') if 'heading_scaled' in r['methods'] else ('heading',)):
    label=policy+('/scaled' if method=='heading_scaled' else '')
    a=matched(path.parent,case,method);entries.append((label,a))
    m=r['methods'][method]
    records.append(dict(case=case,policy=r['variant'],label=label,method=method,archived=archived,GT_native=m['common_gt_used'],APE_native_m=m['common_gt_ape_se3_m'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],ratio=r['wall_total_s']/r['duration_s'],p50_s=r['frame_p50_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],device_MiB=r['sampled_device_peak_MiB'],own_GPU_MiB=r.get('own_process_GPU_peak_MiB'),RAM_MiB=r['CPU_child_peak_RSS_MiB'],contention=r.get('GPU_compute_contention',False),task_id=r['task_id'],source=str(path.relative_to(R))))
  if not entries:continue
  support=set(np.round(entries[0][1][:,0],6))
  for _,a in entries[1:]:support&=set(np.round(a[:,0],6))
  times=np.array(sorted(support));truth=None;values={}
  for label,a in entries:
   lookup={t:i for i,t in enumerate(np.round(a[:,0],6))};rows=a[[lookup[t] for t in times]]
   if truth is None:truth=rows[:,4:7]
   np.testing.assert_allclose(rows[:,4:7],truth,rtol=0,atol=1e-8)
   values[label]=rigid_rmse(rows[:,1:4],truth)
  paired[case]=dict(GT=len(times),APE_SE3_m=values,protocol='same timestamp+GT-position intersection, oneSE3 per output,scale1')
  for row in records:
   if row['case']==case:row.update(GT_paired=len(times),APE_paired_m=values[row['label']])
 for row in records:
  raw=json.loads((R/row['source']).read_text())
  row.update(input_frames=raw['processed_frames'],emitted_frames=raw.get('gyro_summary',{}).get('emitted_frames'),GT_total=raw['methods'][row['method']]['common_gt_total'])
 learned=[]
 for path in sorted((D/'gpu').glob('learned*/*/*/result.json')):
  if path.parts[-4]=='learned_reference':continue
  r=json.loads(path.read_text());frames=json.loads(path.with_name('frames.json').read_text())
  ratios=[f['median_depth_ratio_to_sparse_raw'] for f in frames if f['median_depth_ratio_to_sparse_raw'] is not None]
  r.update(depth_ratio_to_sparse_raw_median=float(np.median(ratios)),depth_ratio_to_sparse_raw_min=float(min(ratios)),depth_ratio_to_sparse_raw_max=float(max(ratios)),finite_fraction_min=min(f['finite_positive_depth_fraction'] for f in frames),source=str(path.relative_to(R)))
  learned.append(r)
 proof=validate()
 result=dict(paired=paired,runs=records,learned=learned,live_validation=proof,current_full=sum(not r['archived'] and r['method']=='heading' and r['source'].startswith(str(D.relative_to(R))) for r in records),total_new_full=sum(not r['archived'] and r['method']=='heading' for r in records),smokes=len(list((D/'gpu/jobs').glob('*/*/smoke/result.json'))),errors=[str(p.relative_to(R)) for p in (D/'gpu').rglob('error.txt')],caveats=['n1, no repeat variance','cachedSPCT3 timing excludes frontend inference','Terra GPS reference assumes zero height','M3ED +1.5px inherited rig-specific calibration','sparse agreement is not depth GT; learned probes are not APE'])
 (D/'analysis.json').write_text(json.dumps(result,indent=2));plot(result);return result
def plot(result):
 os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-depth5h-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/vio-depth5h-cache')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 values=result['paired']['m3ed']['APE_SE3_m']
 labels=[k for k in ('all','drop','late','live_all/scaled','live_late/scaled','mono_raw','mono_stereo','metric_consensus','point_budget','birth_only') if k in values]
 fig,ax=plt.subplots(figsize=(8,3.8));y=np.arange(len(labels))
 colors=['#238677' if '/scaled' in k else '#868e96' for k in labels]
 ax.barh(y,[values[k] for k in labels],color=colors);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('APE RMSE, м · одно SE(3), масштаб 1')
 for i,k in enumerate(labels):ax.text(values[k]+.2,i,f'{values[k]:.3f}',va='center',fontsize=9)
 ax.set_xlim(0,max(values[k] for k in labels)*1.18);ax.set_title(f'M3ED: независимые стереоякоря снимают основную ошибку · {result["paired"]["m3ed"]["GT"]} общих GT')
 ax.spines[['top','right']].set_visible(False);fig.tight_layout()
 plt.rcParams['svg.fonttype']='none';fig.savefig(D/'m3ed-approaches.svg');plt.close(fig)
if __name__=='__main__':
 r=build();print(json.dumps(dict(current_full=r['current_full'],smokes=r['smokes'],learned=len(r['learned']),live=r['live_validation']),indent=2))
