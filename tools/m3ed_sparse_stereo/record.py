import json,yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205';a=json.loads((D/'analysis.json').read_text())
def write(path,fields,body):
 text='---\n'+yaml.safe_dump(fields,sort_keys=False,allow_unicode=True)+'---'+body;assert len(text.encode())<=3000,(path,len(text.encode()));path.write_text(text)
for path in (D/'gpu/jobs/m3ed').glob('*/*/result.json'):
 r=json.loads(path.read_text());name=f'sparse-stereo-m3ed-{r["variant"].replace("_","-")}-{r["mode"]}-20261205';dest=R/'kg/nodes/exp'/f'{name}.md';_,h,b=dest.read_text().split('---',2);s=yaml.safe_load(h);s['status']='done'
 m=dict(frames=r['processed_frames'],emitted=r['gyro_summary']['emitted_frames'],wall_s=r['wall_total_s'],recording_s=r['duration_s'],p95_s=r['frame_p95_s'],allocated_MiB=r['memory']['peak_allocated_mib'],reserved_MiB=r['memory']['peak_reserved_mib'],own_GPU_MiB=r['own_process_GPU_peak_MiB'],device_MiB=r['sampled_device_peak_MiB'],RAM_MiB=r['CPU_child_peak_RSS_MiB'])
 if r['mode']=='full':m.update(APE_common_m=a['paired']['native' if r['variant'].startswith('native_') else r['variant']]['APE_m'],GT_common=a['GT_common'])
 s['metrics']={k:v for k,v in m.items() if v is not None};s['raw']=[dict(kind='result',uri='proj://'+str(path.relative_to(R))),dict(kind='clearml',uri='clearml://'+r['task_id']),dict(kind='setup',uri='proj://'+str(path.parent.parent.joinpath('setup.json').relative_to(R)))];write(dest,s,b)
for path in (D/'gpu/jobs/m3ed').glob('*/*/error.txt'):
 if path.with_name('result.json').exists():continue
 v,mode=path.parts[-3:-1];dest=R/'kg/nodes/exp'/f'sparse-stereo-m3ed-{v.replace("_","-")}-{mode}-20261205.md';_,h,b=dest.read_text().split('---',2);s=yaml.safe_load(h);s['status']='failed';s['raw'].append(dict(kind='error',uri='proj://'+str(path.relative_to(R))));write(dest,s,b)
if a['CPU']:
 r=a['CPU'];dest=R/'kg/nodes/exp/sparse-stereo-m3ed-cpu-probe-20261205.md';_,h,b=dest.read_text().split('---',2);s=yaml.safe_load(h);s['status']='done';s['metrics']=dict(CPU_wall_s=r['CPU_total_s'],CPU_RSS_MiB=r['CPU_peak_RSS_MiB'],paired_observations=r['paired_GT']['native']['observations'],native_relerr=r['paired_GT']['native']['median_abs_relative'],sparse_relerr=r['paired_GT']['sparse']['median_abs_relative']);s['raw']=[dict(kind='result',uri='proj://results/m3ed-sparse-stereo-20261205/cpu-probe/result.json'),dict(kind='clearml',uri='clearml://'+r['task_id']),dict(kind='setup',uri='proj://results/m3ed-sparse-stereo-20261205/cpu-setup.json')];write(dest,s,b)
if a['stage_complete']:
 for dest in (R/'kg/nodes/exp').glob('sparse-stereo-m3ed-*-20261205.md'):
  _,h,b=dest.read_text().split('---',2);s=yaml.safe_load(h)
  if s['status']=='planned':s['status']='abandoned';write(dest,s,b+'\nNot executed due budget/dependency gate; not a method result.\n')
if all(v in a['paired'] for v in ('common_sgbm','common_sparse','sparse_fill')):
 p=a['paired'];claim=f'M3ED sameSPCT3,{a["GT_common"]}commonGT,SE3scale1,n1: commonSGM{p["common_sgbm"]["APE_m"]:.4f}m, commonSparse{p["common_sparse"]["APE_m"]:.4f}m, sparseFill{p["sparse_fill"]["APE_m"]:.4f}m. Fixed.5px sigma,+1.5px; source and coverage separated. No long-lived landmark bank tested.'
 s=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim,evidence=[dict(id=f'exp/sparse-stereo-m3ed-{v.replace("_","-")}-full-20261205',rel='supports') for v in ('common_sgbm','common_sparse','sparse_fill')],raw=[dict(kind='paired-eval',uri='proj://results/m3ed-sparse-stereo-20261205/analysis.json')]);assert len(claim)<=400;write(R/'kg/nodes/finding/m3ed-fixed-tracks-sparse-stereo-source-and-coverage-20261205.md',s,'\nFixed raw2D cache; independently checked causal stereo requests. Raw camera source checked byte-equivalent to frontend left images. GT triangulation only diagnostic.\n')
print('Recorded sparse depth stage as draft')
scale=D/'scale-diagnostic.json'
if scale.exists():
 q=json.loads(scale.read_text());p=R/'kg/nodes/exp/m3ed-scale-freeze-and-time-diagnostic-20261205.md';_,h,b=p.read_text().split('---',2);s=yaml.safe_load(h);s['status']='done';s['metrics']={k+'_APE_m':v['APE_m'] for k,v in q['replays'].items()};s['metrics']['GT']=q['replays']['raw']['GT'];s['raw']=[dict(kind='result',uri='proj://results/m3ed-sparse-stereo-20261205/scale-diagnostic.json'),dict(kind='windows',uri='proj://results/m3ed-sparse-stereo-20261205/scale-windows.csv'),dict(kind='setup',uri='proj://results/m3ed-sparse-stereo-20261205/scale-diagnostic-setup.json')];write(p,s,b)
 v=q['replays'];claim=f'M3ED savedcausal replay,{v["raw"]["GT"]}sameGT,oneSE3scale1,n1: dynamic{v["dynamic"]["APE_m"]:.4f}m; freezeafter5updates(47.76s){v["freeze_after5"]["APE_m"]:.4f}m; exploratoryfirstproposal(11.76s){v["first_proposal"]["APE_m"]:.4f}m. NoGTingainchoice; fixedlate gainmatchesdynamic onthisroute,not universal rule.'
 s=dict(review='draft',author='codex',date='2026-12-05',status='tentative',claim=claim,evidence=[dict(id='exp/m3ed-scale-freeze-and-time-diagnostic-20261205',rel='supports'),dict(id='exp/depth5h-m3ed-live-all-full-20261204',rel='context')],answers=['question/m3ed-dynamic-versus-fixed-scale-20261205'],raw=[dict(kind='result',uri='proj://results/m3ed-sparse-stereo-20261205/scale-diagnostic.json')]);assert len(claim)<=400;write(R/'kg/nodes/finding/m3ed-fixed-gain-prefix-matches-dynamic-20261205.md',s,'\nSavedposesanddynamicAPE independentlyreproduced. Firstproposal bypassessmoother; originalfreeze1/3/5preservewarmuphistory. Onlineprefixoutputsneverrewritten. Local3sGTscalehistogramsdiagnosticonly.\n')
