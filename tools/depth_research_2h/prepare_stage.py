"""Freeze this stage's sources and commands without touching archived attempts."""
import hashlib,json,runpy,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
runpy.run_path(str(H/'prepare_base.py'),run_name='__main__')
proof={}
for case in ('park','garden'):
 for policy in ('metric_consensus','point_budget','birth_only'):
  job=H/'jobs'/case/policy;setup=json.loads((job/'setup.json').read_text())
  setup.update(stage='2h-20261205',family=policy,initialization_seed=0)
  (job/'setup.json').write_text(json.dumps(setup,indent=2));proof[case+'/'+policy]=setup
for seed in (1,2):
 for family in ('all','mono_raw'):
  variant=f'{family}_seed{seed}';job=H/'jobs/terrasentia'/variant;job.mkdir(exist_ok=True)
  src=H/'jobs/terrasentia/all'
  for name in ('case.json','temporal_depth_birth_only.py'):shutil.copyfile(src/name,job/name)
  entry=(H/'frozen_terra_neural_entry.py').read_text() if family=='mono_raw' else (src/'entry.py').read_text()
  (job/'entry.py').write_text(entry)
  setup=json.loads((src/'setup.json').read_text());cmd=setup['command'];cmd[5]=str(job/'entry.py');cmd[cmd.index('--out')+1]=str(job/'full')
  # Frontend seed belongs to immutable query/track-cache identity. Perturb only
  # the dedicated numerical missing-depth initialization, never cached data.
  cmd[cmd.index('--initial-depth-seed')+1]=str(seed)
  setup.update(variant=variant,stage='2h-20261205',family=family,initialization_seed=seed,global_seed=int(cmd[cmd.index('--seed')+1]),source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (job/'entry.py',job/'temporal_depth_birth_only.py',H/'depth_policies.py')})
  if family=='mono_raw':
   old=json.loads((H/'frozen_terra_neural_setup.json').read_text());setup['neural_birth_completion']=old['neural_birth_completion'];setup['timing']=old['timing']
  (job/'setup.json').write_text(json.dumps(setup,indent=2));proof['terrasentia/'+variant]=setup
(H/'stage-prepared.json').write_text(json.dumps(proof,indent=2));print('Prepared6 primary and4 paired sensitivity variants, noGPUrun')
