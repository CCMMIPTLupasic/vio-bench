"""Draft results for this explicit authorization, without changing old attempts."""
import json,sys,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
# Correct historical prose for all planned/completed nodes, preserving actual values.
for dest in (R/'kg/nodes/exp').glob('depth2h-*-20261205.md'):
 _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head)
 if 'seed' not in s.get('config',{}) or '-retry-' in dest.name:continue
 seed=next((v for v in (1,2) if f'-seed{v}-' in dest.name),0)
 s['config']['seed']=f'Global/frontend seed0 fixed for immutable cache identity; only initial missing-depth seed={seed}'
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000;dest.write_text(text)
for path in (D/'gpu/jobs').glob('*/*/*/result.json'):
 r=json.loads(path.read_text());case,variant,mode=r['case'],r['variant'],r['mode']
 dest=R/'kg/nodes/exp'/f'depth2h-{case}-{variant.replace("_","-")}-{mode}-20261205.md';_,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
 m=dict(frames=r['processed_frames'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'])
 if mode=='full':m.update(heading_APE_m=r['methods']['heading']['common_gt_ape_se3_m'],GT=r['methods']['heading']['common_gt_used'])
 s['metrics']={k:v for k,v in m.items() if v is not None}
 for ref in (dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id'])):
  if ref not in s['raw']:s['raw'].append(ref)
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000,(dest,len(text.encode()));dest.write_text(text)
for path in (D/'gpu/jobs').glob('*/*/*/error.txt'):
 if (path.parent/'result.json').exists():continue
 case,variant,mode=path.parts[-4:-1]
 dest=R/'kg/nodes/exp'/f'depth2h-{case}-{variant.replace("_","-")}-{mode}-20261205.md'
 if not dest.exists():continue
 _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='failed'
 ref=dict(kind='error',uri='proj://'+str(path.relative_to(R)))
 if ref not in s['raw']:s['raw'].append(ref)
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000;dest.write_text(text)
proxy=D/'promotion-proxy.json';premise=D/'promotion-premise.json'
gate_rows=[]
for path in (D/'gpu/missing-reasons').glob('*/result.json'):
 r=json.loads(path.read_text());dest=R/'kg/nodes/exp'/f'depth2h-{r["case"]}-missing-birth-reasons-20261205.md'
 _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
 s['metrics']=dict(frames=r['frames'],queries=r['query_points'],CPU_wall_s=r['CPU_wall_s'],**r['counts'])
 s['raw']=[dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id'])]
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000;dest.write_text(text);gate_rows.append(r)
if len(gate_rows)==5:
 claim=[]
 for r in sorted(gate_rows,key=lambda r:r['case']):
  counts={k:v for k,v in r['counts'].items() if k!='accepted'};reason=max(counts,key=counts.get);missing=r['query_points']-r['counts']['accepted']
  claim.append(f'{r["case"]}:{reason} {counts[reason]}/{missing} missing')
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim='Original-depth firstfailure audit,12uniformframes perroute: '+'; '.join(claim)+'. No gates changed, noGT. Rawmissing does not identify physicalcause of invalid stereo.',evidence=[dict(id=f'exp/depth2h-{r["case"]}-missing-birth-reasons-20261205',rel='supports') for r in gate_rows],raw=[dict(kind='results',uri='proj://results/depth-research-2h-20261205/gpu/missing-reasons')])
 (R/'kg/nodes/finding/depth-birth-missing-gate-decomposition-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nOrdered disjoint categories reproduce original provider mask exactly at all imagepixels. Sparse uniformlysampled frames are not whole-route counts; nearby support and edge rejection can co-occur but firstfailure assigns only one cause.\n')
analysis=json.loads((D/'analysis.json').read_text())
if analysis['primary_completed']==6:
 rows={r['case']:r for r in analysis['policy_comparison'] if r['family']=='point_budget'}
 claim='; '.join(f'{case}: all{rows[case]["baseline_m"]:.3f}->point_budget{rows[case]["APE_m"]:.3f}m ({rows[case]["GT"]}sameGT)' for case in ('park','garden','m3ed'))
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim+'. Perpoint1/N targetdepth precision helps Park/Garden but is not universal; n1,gyroheading,oneSE3scale1,cached frontend.',evidence=[dict(id='exp/depth2h-'+c+'-point-budget-full-20261205',rel='supports') for c in ('park','garden')]+[dict(id='exp/'+c+'-depth-all-full-20261203',rel='context') for c in ('park','garden')]+[dict(id='exp/depth5h-m3ed-point-budget-full-20261204',rel='context'),dict(id='exp/depth5h-m3ed-all-full-20261204',rel='context')],raw=[dict(kind='paired-evaluation',uri='proj://results/depth-research-2h-20261205/analysis.json')])
 (R/'kg/nodes/finding/depth-point-budget-helps-park-garden-not-universal-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nSame archived tracks and prepared geometry. No claim of resource speedup: some wall measurements had other GPU processes. Choosing a per-route policy by testGT would be selection bias.\n')
if len(analysis['sensitivity'])>1:
 rows=analysis['sensitivity'];gains=[r['relative_reduction'] for r in rows]
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=f'Terra weakUniDepth birth completion versus recorded-depth control over{len(rows)} paired initializations: relative APE reduction range{100*min(gains):.2f}%..{100*max(gains):.2f}%, {rows[0]["GT"]}sameGPS,oneSE3scale1. Frontend caches/seed fixed, BA initialization alone perturbed; one route, not cross-dataset robustness.',evidence=[dict(id='exp/depth5h-terrasentia-'+f+'-full-20261204',rel='context') for f in ('all','mono-raw')]+[dict(id=f'exp/depth2h-terrasentia-{f}-seed{r["seed"]}-retry-full-20261205',rel='supports') for r in rows if r['seed'] for f in ('all','mono-raw')],raw=[dict(kind='paired-evaluation',uri='proj://results/depth-research-2h-20261205/analysis.json')])
 (R/'kg/nodes/finding/terrasentia-weak-birth-depth-initialization-sensitivity-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nDescriptive sensitivity over selected seeds, no statistical population claim or GT-based seed selection. GPS reference assumes zero height. Failed strict-cache smoke attempts retained separately.\n')
far=[r for r in analysis['full_results'] if r['variant']=='far_init']
if far:
 f=far[0];base=next(r['baseline_m'] for r in analysis['policy_comparison'] if r['case']=='m3ed')
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=f'M3ED missingbirth rho initialized at existing solverfloor1e-3 yields APE{f["APE_native_m"]:.6f}m versus control{base:.6f}m on{f["GT_native"]}GT,oneSE3scale1,n1. No substantial gain; distant initialization alone does not remove route scale drift.',evidence=[dict(id='exp/depth2h-m3ed-far-init-full-20261205',rel='supports'),dict(id='exp/depth5h-m3ed-all-full-20261204',rel='context')],raw=[dict(kind='result',uri='proj://'+f['source']),dict(kind='coverage-check',uri='proj://results/depth-research-2h-20261205/birth-coverage.json')])
 (R/'kg/nodes/finding/m3ed-far-initial-depth-alone-insufficient-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nAll measured depth priors and weights unchanged. Full birth-coverage audit verifies75,254 missing points actually reinitialized; no exact-infinity landmark model implemented. Runtime under substantial foreignGPUload; no speed claim.\n')
if proxy.exists() and premise.exists():
 q=json.loads(proxy.read_text());a=json.loads(premise.read_text());t=a['moving_window_totals'];raw=json.loads((D/'promotion-export/result.json').read_text())
 dest=R/'kg/nodes/exp/depth2h-m3ed-independent-stereo-promotion-proxy-20261205.md';_,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head);s['status']='done'
 s['metrics']=dict(windows=len(q['windows']),missing_moving=t['missing'],native_three_span4=t['later_three_span4'],GT_valid_missing=t['GT_valid_missing'],GT_beyond_range=t['GT_missing_beyond_configured_range'],promoted=sum(len(w['accepted']) for w in q['windows']),GT_scored=sum(w['scored_points'] for w in q['windows']),CPU_export_s=raw['CPU_wall_s'],CPU_analysis_s=q['CPU_analysis_s'])
 s['raw']=[dict(kind='result',uri='proj://results/depth-research-2h-20261205/promotion-proxy.json'),dict(kind='premise',uri='proj://results/depth-research-2h-20261205/promotion-premise.json'),dict(kind='clearml',uri='clearml://'+raw['task_id'])]
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---'+body;assert len(text.encode())<=3000;dest.write_text(text)
 node=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=f'M3ED7selected moving CT3 windows: only{t["later_three_span4"]}/{t["missing"]} missingbirth instances have3laternativeZ spanning4frames; {t["GT_missing_beyond_configured_range"]}/{t["GT_valid_missing"]} GT-triangulable missingbirth points beyondconfigured{a["configured_range_max_m"]:.3f}m. Strict independent-metric promotion has verylowcoverage; not a newVOresult.',evidence=[dict(id='exp/depth2h-m3ed-independent-stereo-promotion-proxy-20261205',rel='supports')],raw=[dict(kind='availability',uri='proj://results/depth-research-2h-20261205/promotion-premise.json'),dict(kind='method',uri='proj://results/depth-research-2h-20261205/promotion-proxy.json')])
 (R/'kg/nodes/finding/m3ed-missing-depth-late-availability-limited-20261205.md').write_text('---\n'+yaml.safe_dump(node,allow_unicode=True,sort_keys=False)+'---\nSelected, quality-gated GT+CT3 reference, not measuredLiDARtruth or full-route point counts. Far-depth limits and sparse reacquisition both matter. Two promoted moving points have usableGT; six stationary promotions cannot be checked by temporal triangulation.\n')
if '--finalize' in sys.argv:
 for dest in (R/'kg/nodes/exp').glob('depth2h-*-20261205.md'):
  _,head,body=dest.read_text().split('---',2);s=yaml.safe_load(head)
  if '-far-init-' in dest.name and not (D/'optional-complete.json').exists():continue
  if '-retry-' in dest.name and not (D/'retry-complete.json').exists():continue
  if '-missing-birth-reasons-' in dest.name and not (D/'missing-reasons-complete.json').exists():continue
  if s['status']=='planned':
   s['status']='abandoned';dest.write_text('---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---\nNot completed before renewed2h deadline; not a method-level failure.\n')
print('Recorded renewed-stage results as draft')
