"""Idempotent draft KG updates; call between kg-sync and kg lint/sync."""
import json,sys,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
def put(path,node,body):
 s='---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---'+body
 assert len(s.encode())<=3000,(path,len(s.encode()))
 path.write_text(s)
def main():
 count=0
 for path in (D/'gpu').glob('jobs/*/*/*/admission_aborted.json'):
  case,policy,mode=path.parts[-4:-1]
  dest=R/'kg/nodes/exp'/f'depth5h-{case}-{policy.replace("_","-")}-{mode}-20261204.md'
  _,head,body=dest.read_text().split('---',2);node=yaml.safe_load(head);node['status']='abandoned'
  node['raw']=[dict(kind='admission_wait',uri='proj://'+str(path.relative_to(R)))]+node['raw'][:1]
  body='\nNo GPU odometry child started. Strict idle-GPU admission was interrupted due to foreign load; numeric method retried under a separate preregistered _shared experiment. Not a method failure.\n'
  put(dest,node,body)
 for path in (D/'gpu').glob('jobs/*/*/*/result.json'):
  r=json.loads(path.read_text());case,policy,mode=r['case'],r['variant'],r['mode']
  dest=R/'kg/nodes/exp'/f'depth5h-{case}-{policy.replace("_","-")}-{mode}-20261204.md'
  _,head,body=dest.read_text().split('---',2);node=yaml.safe_load(head)
  node['status']='done';memory=r['memory']
  m=dict(frames=r['processed_frames'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],frame_p95_s=r['frame_p95_s'],allocated_MiB=memory['peak_allocated_mib'],reserved_MiB=memory['peak_reserved_mib'],device_MiB=r['sampled_device_peak_MiB'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'])
  if mode=='full':
   m.update(heading_APE_m=r['methods']['heading']['common_gt_ape_se3_m'],GT=r['methods']['heading']['common_gt_used'])
   if 'heading_scaled' in r['methods']:m['scaled_APE_m']=r['methods']['heading_scaled']['common_gt_ape_se3_m']
  node['metrics']={k:v for k,v in m.items() if v is not None};assert len(node['metrics'])<=12
  for ref in (dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id'])):
   if ref not in node['raw']:node['raw'].append(ref)
  put(dest,node,body);count+=1
 for path in sorted((D/'gpu').glob('learned*/*/*/result.json')):
  if path.parts[-4]=='learned_reference':continue
  r=json.loads(path.read_text());dest=R/'kg/nodes/exp'/f'depth5h-{r["case"]}-{r["model"]}-probe-20261204.md'
  _,head,body=dest.read_text().split('---',2);node=yaml.safe_load(head);node['status']='done'
  node['metrics']={k:r[k] for k in ('frames','model_load_s','first_inference_s','warm_p50_s','warm_p95_s','peak_allocated_MiB','peak_reserved_MiB','device_peak_MiB','own_process_GPU_peak_MiB','CPU_peak_RSS_MiB') if r[k] is not None}
  for ref in (dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id'])):
   if ref not in node['raw']:node['raw'].append(ref)
  put(dest,node,body);count+=1
 proof=D/'live-independent-check.json'
 if proof.exists():
  rows=json.loads(proof.read_text());evidence=[];parts=[]
  for r in rows:
   result=json.loads((D/'gpu/jobs/m3ed'/r['variant']/'full/result.json').read_text())
   old=result['methods']['heading']['common_gt_ape_se3_m'];parts.append(f'{r["variant"]}:{old:.3f}->{r["APE_independent_m"]:.3f}m')
   evidence.append(dict(id=f'exp/depth5h-m3ed-{r["variant"].replace("_","-")}-full-20261204',rel='supports'))
  if rows:
   node=dict(review='draft',author='codex',date='2026-12-04',status='tentative',claim='Fresh sparse stereo inside cachedCT3/BA M3ED,n1,1191sameGT,oneSE3scale1: '+', '.join(parts)+'. Past-only windows correct futuresteps; independent prefix/score checks pass; SPCT3 inference excluded, inherited rigcalibration.',evidence=evidence,raw=[dict(kind='validation',uri='proj://results/depth-research-5h-20261204/live-independent-check.json'),dict(kind='source',uri='proj://tools/depth_research_5h/live_scale.py')])
   put(R/'kg/nodes/finding/m3ed-live-sparse-stereo-scale-20261204.md',node,'\nDraft. Fresh stereo measurements and causal scale updates executed inside the same trajectory loop. Startup-relative9s phase differs from archived fixed-anchor replay. No generalization claim from one calibrated route.\n')
 reference=D/'reference-comparison.json'
 if reference.exists():
  q=json.loads(reference.read_text())
  for name in ('cpu','ffs','unidepth'):
   dest=R/'kg/nodes/exp'/f'depth5h-m3ed-{name}-reference-20261204.md';_,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
   if name=='cpu':
    raw=json.loads((D/'gpu/depth_reference/result.json').read_text());s['metrics']={k:raw[k] for k in ('quality_points','observations','frames','CPU_wall_s')};task_id=raw['task_id']
   else:
    v=q['methods'][name];m=v['common_stereo'];s['metrics']=dict(common_observations=m['observations'],common_points=m['points'],median_Z_ratio=m['observation_median_ratio'],median_abs_relative_error=m['observation_median_abs_rel'],point_median_abs_relative_error=m['point_median_abs_rel'],missing_stereo_Z_ratio=v['missing_stereo']['observation_median_ratio']);task_id=q['model_task_ids'][name]
   for link in (dict(kind='result',uri='proj://results/depth-research-5h-20261204/reference-comparison.json'),dict(kind='clearml',uri='clearml://'+task_id)):
    if link not in s['raw']:s['raw'].append(link)
   put(dest,s,body)
 analysis=json.loads((D/'analysis.json').read_text());m=analysis['paired']['m3ed'];t=analysis['paired']['terrasentia'];tv=t['APE_SE3_m'];mv=m['APE_SE3_m'];base=dict(review='draft',author='codex',date='2026-12-05',status='tentative')
 findings=[('terrasentia-weak-neural-birth-improves-20261205',f'Terra,n1,{t["GT"]}sameGPS,oneSE3scale1: weak UniDepthV2 birth-only hole completion {tv["all"]:.6f}->{tv["mono_raw"]:.6f}m; stereo-aligned completion{tv["mono_stereo"]:.6f}m. M3ED raw completion{mv["mono_raw"]:.3f}m vscontrol{mv["all"]:.3f}m, no transfer gain. Not a calibrated metric depth model.',['terrasentia-all','terrasentia-mono-raw','terrasentia-mono-stereo','m3ed-mono-raw-shared']),('terrasentia-late-self-gates-causal-ablation-20261205',f'Terra,n1,{t["GT"]}sameGPS: late{tv["late"]:.3f}m,remove residual gate{tv["no_residual"]:.3f},remove source gate{tv["no_source"]:.3f},remove both{tv["no_self"]:.3f}; all-depth{tv["all"]:.3f}. Supports feedback gate regression in this setup; same intervention barely changes M3ED.',['terrasentia-late','terrasentia-no-residual','terrasentia-no-source','terrasentia-no-self']),('m3ed-simple-depth-information-cap-regresses-20261205',f'Corrected M3ED,n1,{m["GT"]}sameGT: target-depth1/N per landmark{mv["point_budget"]:.3f}m,birth-only{mv["birth_only"]:.3f} vsall{mv["all"]:.3f}. This fixed information-cap intervention worsens scale; simple repeat-overweight explanation not supported for corrected setup.',['m3ed-all','m3ed-point-budget-shared','m3ed-birth-only'])]
 for slug,claim,parents in findings:
  node=dict(base,claim=claim,evidence=[dict(id='exp/depth5h-'+p+'-full-20261204',rel='supports') for p in parents],raw=[dict(kind='paired',uri='proj://results/depth-research-5h-20261204/analysis.json')])
  put(R/'kg/nodes/finding'/f'{slug}.md',node,'\nSingle fixed-seed run; source metrics and actual coverage checked on common GT. No universal improvement claim.\n')
 if reference.exists():
  s=q['methods'];claim=f'M3ED selected77frames,{q["paired_valid_observations"]}same observations,{q["paired_valid_points"]}points: median|Z/Zref-1| correctedSGBM{s["SGBM_plus1p5"]["common_stereo"]["observation_median_abs_rel"]:.3f},FFS{s["ffs"]["common_stereo"]["observation_median_abs_rel"]:.3f},UniDepth{s["unidepth"]["common_stereo"]["observation_median_abs_rel"]:.3f}. GT+CT3 triangulation diagnostic, not LiDAR truth; noGT in model or VO.'
  node=dict(base,claim=claim,evidence=[dict(id=f'exp/depth5h-m3ed-{name}-reference-20261204',rel='supports') for name in ('cpu','ffs','unidepth')],raw=[dict(kind='depth_comparison',uri='proj://results/depth-research-5h-20261204/reference-comparison.json')])
  put(R/'kg/nodes/finding/m3ed-learned-depth-not-better-reference-20261205.md',node,'\nSelected motion/track-quality gates; shared valid support across all depth sources. Dense prediction alone is not reliable hole completion.\n')
 if '--finalize' in sys.argv:
  for dest in (R/'kg/nodes/exp').glob('depth5h-*-20261204.md'):
   _,head,body=dest.read_text().split('---',2);node=yaml.safe_load(head)
   if node['status']!='planned':continue
   node['status']='abandoned';put(dest,node,'\nNot completed within authorized5h stage; no valid full-route result. Interrupted admission attempts were separately retried as _shared; Park/Garden remaining jobs need another authorized compute stage. This is not a method-level failure.\n')
 receipt=D/'clearml-final-report-receipt.json'
 if receipt.exists():
  reporting=json.loads(receipt.read_text());assert reporting['all_present']
  destinations=[R/'kg/nodes/finding'/(slug+'.md') for slug,_,_ in findings]
  destinations += [p for p in (R/'kg/nodes/finding/m3ed-learned-depth-not-better-reference-20261205.md',R/'kg/nodes/finding/m3ed-live-sparse-stereo-scale-20261204.md') if p.exists()]
  for dest in destinations:
   _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head)
   ref=dict(kind='report',uri='clearml://'+reporting['task_id'])
   if ref not in s['raw']:s['raw'].append(ref)
   put(dest,s,body)
 print('Recorded',count,'completed jobs; new findings remain draft')
if __name__=='__main__':main()
