"""Draft records for completed/failed attempts; preserve unexecuted setup nodes."""
import json,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205';a=json.loads((D/'analysis.json').read_text())
for path in (D/'gpu/jobs').glob('*/*/*/result.json'):
 r=json.loads(path.read_text());case,variant,mode=r['case'],r['variant'],r['mode'];dest=R/'kg/nodes/exp'/f'mechanism-{case}-{variant.replace("_","-")}-{mode}-20261205.md'
 _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
 metric=dict(frames=r['processed_frames'],emitted=r['gyro_summary']['emitted_frames'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'])
 if mode=='full':
  paired=a['paired'][case];metric.update(APE_common_m=paired['APE_m'][variant],GT_common=paired['GT'])
 s['metrics']={k:v for k,v in metric.items() if v is not None}
 for ref in (dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id']),dict(kind='setup',uri='proj://'+str(path.parent.parent.joinpath('setup.json').relative_to(R)))):
  if ref not in s['raw']:s['raw'].append(ref)
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000,(dest,len(text.encode()));dest.write_text(text)
for path in (D/'gpu/jobs').glob('*/*/*/error.txt'):
 if path.with_name('result.json').exists():continue
 case,variant,mode=path.parts[-4:-1];dest=R/'kg/nodes/exp'/f'mechanism-{case}-{variant.replace("_","-")}-{mode}-20261205.md'
 _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='failed';ref=dict(kind='error',uri='proj://'+str(path.relative_to(R)))
 if ref not in s['raw']:s['raw'].append(ref)
 dest.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body)
if a['input_audit']:
 q=a['input_audit'];dest=R/'kg/nodes/exp/mechanism-m3ed-input-audit-20261205.md';_,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
 s['metrics']=dict(frames=q['frames'],queries=q['points'],native=q['variants']['native']['accepted'],range_only=q['variants']['range_only']['accepted'],geometry_first=q['variants']['geometry_first']['accepted'],range_lost=q['variants']['range_only']['lost'],geometry_lost=q['variants']['geometry_first']['lost'],CPU_wall_s=q['CPU_wall_s'])
 s['raw']=[dict(kind='result',uri='proj://results/depth-mechanism-ablation-20261205/gpu/input-audit.json'),dict(kind='clearml',uri='clearml://'+q['task_id'])];dest.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body)
if a['stage_complete']:
 for dest in (R/'kg/nodes/exp').glob('mechanism-*-20261205.md'):
  _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head)
  if s['status']=='planned':s['status']='abandoned';dest.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---\nNot executed before budget/dependency gate; not a method-level result.\n')
historical=D/'historical-diagnostic.json'
for case,pair in a['paired'].items():
 values=pair['APE_m']
 if case=='m3ed' and all(v in values for v in ('native','range_only','geometry_first')):
  claim='M3ED samecachedSPCT3,gyroheading,n1,'+str(pair['GT'])+'sameGT,oneSE3scale1: '+', '.join(f'{v}={values[v]:.6f}m' for v in ('native','range_only','geometry_first'))+'. Gateorder changed; commonacceptedrho/precision exact. Moredepthcoverage is not a quality guarantee.'
  ev=[dict(id=f'exp/mechanism-m3ed-{v.replace("_","-")}-full-20261205',rel='supports') for v in ('native','range_only','geometry_first')]
  node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim,evidence=ev,raw=[dict(kind='paired-eval',uri='proj://results/depth-mechanism-ablation-20261205/analysis.json')])
  (R/'kg/nodes/finding/m3ed-depth-gate-order-controlled-result-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nNativecontrol independently reproduces priorAPE. NoGT input; allcamera framesprocessed, actualposecoverage andresourcecontention recorded.\n')
 if case=='terrasentia':
  completed=[];ev=[]
  for seed in (0,1):
   names=[f'{v}_s{seed}' for v in ('native','mono_init','mono_prior','mono_both')]
   if not all(name in values for name in names):continue
   completed.append('seed'+str(seed)+':'+','.join(f'{v}={values[v]:.6f}m' for v in names))
   ev += [dict(id=f'exp/mechanism-terrasentia-{v.replace("_","-")}-full-20261205',rel='supports') for v in names]
  if completed:
   compact=[]
   for seed in (0,1):
    keys=[f'{v}_s{seed}' for v in ('native','mono_init','mono_prior','mono_both')]
    if all(k in values for k in keys):compact.append(f's{seed}:'+','.join(f'{values[k]:.4f}' for k in keys))
   claim=f'Terra {pair["GT"]}sameGPS,globalSE3scale1,native/init/prior/both: '+'; '.join(compact)+'. PersistentNNprior retains gain; directinit alone doesnot. SameNNpackets; archivedcontrols reproduced. One route,not linear physicaldrift attribution.'
   assert len(claim)<=400
   node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim,evidence=ev,raw=[dict(kind='paired-eval',uri='proj://results/depth-mechanism-ablation-20261205/analysis.json')])
   text='---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\n'+ '; '.join(completed)+'\nDirect I switch preservesoriginaldefaultinitializationrule whenoff; P canindirectlyaffectfuturemedian throughBA. NativeZED andtargetdepth unchanged. Single route;GPSreference assumeszeroheight.\n';assert len(text.encode())<=3000
   (R/'kg/nodes/finding/terrasentia-neural-birth-factorial-controlled-result-20261205.md').write_text(text)
if historical.exists():
 q=json.loads(historical.read_text());b=q['runs']['all'];n=q['runs']['mono_raw']
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=f'Terra completedseed0,1773sameGPS: referenceXY accounts{100*q["reference_XY_share_of_MSE_reduction"]:.2f}% of native->weakNN SE3MSE decline. Oracle scale{b["scale_oracle_diagnostic"]:.6f}->{n["scale_oracle_diagnostic"]:.6f}; afteroracle scale residualAPE{b["APE_Sim3_diagnostic_m"]:.6f}->{n["APE_Sim3_diagnostic_m"]:.6f}m. Consistentwithscale contribution; not causal attribution to init/prior or measureddepthtruth.',evidence=[dict(id='exp/depth5h-terrasentia-all-full-20261204',rel='supports'),dict(id='exp/depth5h-terrasentia-mono-raw-full-20261204',rel='supports')],raw=[dict(kind='diagnostic',uri='proj://results/depth-mechanism-ablation-20261205/historical-diagnostic.json')])
 (R/'kg/nodes/finding/terrasentia-neural-gain-reference-axes-and-scale-diagnostic-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nOriginal mainmetrics keep scale1. ReferenceZ assumes planarGPS; X/Y/Z are components afterglobalSE3. Oracle-scale decomposition describes evaluation energy, not an isolated cause ofmethodimprovement.\n')
print('Recorded stage attempts as draft')
