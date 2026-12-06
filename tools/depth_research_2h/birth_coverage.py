"""Full-route query-depth coverage, distinct from selected-window diagnostics."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'


def build():
 rows=[]
 for case in ('m3ed','terrasentia','rosario','park','garden'):
  base=R/'results'/('depth-scale-trials-20261203' if case in ('park','garden') else 'depth-research-5h-20261204')/'gpu/jobs'/case/'all/full'
  path=base/'birth_depth_history.jsonl'
  if not path.exists():
   candidates=[p.parent for stage in ('depth-research-2h-20261205','depth-research-5h-20261204') for p in (R/'results'/stage/'gpu/jobs'/case).glob('point_budget*/full/result.json') if (p.parent/'birth_depth_history.jsonl').exists()]
   if not candidates:continue
   base=candidates[0];path=base/'birth_depth_history.jsonl'
  records=[json.loads(line) for line in path.read_text().splitlines()]
  total=sum(r['valid_queries'] for r in records);missing=sum(r['missing_birth_points'] for r in records)
  born=sum(r['birth_depth_points'] for r in records);assert born+missing==total
  assert len(records)==json.loads((base/'result.json').read_text())['processed_frames']
  rows.append(dict(case=case,frames=len(records),valid_queries=total,birth_depth_points=born,missing_birth_points=missing,missing_fraction=missing/total,source=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 far=D/'gpu/jobs/m3ed/far_init/full';same=None
 if (far/'result.json').exists():
  old=R/next(r['source'] for r in rows if r['case']=='m3ed')
  compare=lambda p:[(r['frame'],r['valid_queries'],r['birth_depth_points'],r['missing_birth_points']) for r in map(json.loads,p.read_text().splitlines())]
  assert compare(old)==compare(far/'birth_depth_history.jsonl')
  stats=json.loads((far/'run_stats.json').read_text())
  initialized=stats['frontend']['far_initialized_missing']
  assert initialized==next(r['missing_birth_points'] for r in rows if r['case']=='m3ed')
  same=dict(birth_depth_coverage_unchanged=True,missing_points_reinitialized=initialized)
 neural=[]
 for case in ('m3ed','terrasentia'):
  original=next(r for r in rows if r['case']==case)
  for family in ('mono_raw','mono_stereo'):
   candidates=[p for p in (R/'results/depth-research-5h-20261204/gpu/jobs'/case).glob(f'{family}*/full/birth_depth_history.jsonl') if p.with_name('result.json').exists()]
   if not candidates:continue
   path=candidates[0];rr=[json.loads(line) for line in path.read_text().splitlines()]
   total=sum(r['valid_queries'] for r in rr);born=sum(r['birth_depth_points'] for r in rr)
   assert total==original['valid_queries']
   neural.append(dict(case=case,family=family,valid_queries=total,native_birth_points=original['birth_depth_points'],native_plus_neural_birth_points=born,native_fraction=original['birth_depth_points']/total,completed_fraction=born/total,source=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 result=dict(rows=rows,neural_birth_coverage=neural,far_initializer_check=same,scope='Every valid query at birth in completed native-depth runs: all controls when available, otherwise point_budget (target weights only, unchanged birth sampling). Point-frame instances, not globally unique landmarks. No GT required. Neural coverage means an assigned prior, not independently correct measured depth.')
 terra=R/'results/depth-research-5h-20261204/gpu/jobs/terrasentia'
 timings=[json.loads(line)['wall_s'] for line in (terra/'mono_raw/full/birth_completion_history.jsonl').read_text().splitlines()]
 native=json.loads((terra/'all/full/result.json').read_text());nn=json.loads((terra/'mono_raw/full/result.json').read_text())
 assert not native['GPU_compute_contention'] and not nn['GPU_compute_contention']
 total=sum(timings);wall=nn['wall_total_s'];result['neural_cost']=dict(calls=len(timings),completion_total_s=total,completion_p50_s=sorted(timings)[len(timings)//2],whole_cached_run_s=wall,baseline_cached_run_s=native['wall_total_s'],observed_wall_difference_s=wall-native['wall_total_s'],completion_wall_share=total/wall,ideal_half_completion_saving_s=total/2,scope='One measured pair with no other GPU processes detected; helper includes image read, inference, postprocessing. Hypothetical half-call saving is an upper bound at fixed other work, not observed speedup; SPCT3 inference excluded.')
 (D/'birth-coverage.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(build(),indent=2))
