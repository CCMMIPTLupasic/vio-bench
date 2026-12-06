"""Preserve strict cached-data identity; perturb only the BA initializer."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
manifest={}
for seed in (1,2):
 for family in ('all','mono_raw'):
  src=H/'jobs/terrasentia'/f'{family}_seed{seed}'
  variant=f'{family}_seed{seed}_retry';job=src.with_name(variant)
  assert not job.exists();job.mkdir()
  for name in ('case.json','temporal_depth_birth_only.py'):shutil.copyfile(src/name,job/name)
  entry=(src/'entry.py').read_text();needle='manual_seed(a.initial_depth_seed + n)'
  assert entry.count(needle)==1
  entry=entry.replace(needle,f'manual_seed({seed} + n)')
  install='        install_queries(slam, a, LV, torch, frontend_identity)\n';assert entry.count(install)==1
  entry=entry.replace(install,install+f"        slam.frontend_stats['BA_initial_depth_seed'] = {seed}\n")
  compile(entry,str(job/'entry.py'),'exec');(job/'entry.py').write_text(entry)
  setup=json.loads((src/'setup.json').read_text());cmd=setup['command'];cmd[5]=str(job/'entry.py');cmd[cmd.index('--out')+1]=str(job/'full')
  cmd[cmd.index('--initial-depth-seed')+1]='0'
  setup.update(variant=variant,initialization_seed=seed,global_seed=0,cache_initialization_seed=0,
   technical_correction='Keep original cache manifest initial_depth_seed0; actual BA initializer is separately pinned in generatedentry and run_stats BA_initial_depth_seed. Strict cache/query comparisons stay enabled; source cache untouched.',
   failed_attempt_preserved=str(src),source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (job/'entry.py',job/'temporal_depth_birth_only.py',H/'depth_policies.py')})
  (job/'setup.json').write_text(json.dumps(setup,indent=2));manifest['terrasentia/'+variant]=setup
(H/'retry-prepared.json').write_text(json.dumps(manifest,indent=2));print('Prepared retries with strict original frontend identity and explicit independent BA seed')
