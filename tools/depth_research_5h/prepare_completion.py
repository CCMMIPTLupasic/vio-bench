"""Private birth-only neural completion; raw target stereo provider unchanged."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
manifest={}
for case in ('m3ed','terrasentia'):
 for policy in ('mono_raw','mono_stereo'):
  source=H/'jobs'/case/'all';job=H/'jobs'/case/policy;job.mkdir(exist_ok=True)
  for f in ('case.json','temporal_depth_birth_only.py'):shutil.copyfile(source/f,job/f)
  entry=(source/'entry.py').read_text();needle='    def load(k):\n'
  assert entry.count(needle)==1
  entry=entry.replace(needle,"    from birth_completion import BirthCompletion\n    birth_completer=BirthCompletion(rgbd.intrinsics,a.z_max,a.out,"+repr(policy)+")\n"+needle)
  needle='            invd, precision = rgbd.load(int(rows[k][0]), rows[k][1])\n'
  assert entry.count(needle)==1
  entry=entry.replace(needle,needle+'            invd, precision = birth_completer.complete(Path(mav)/"cam0/data"/rows[k][1],invd,precision,int(rows[k][0]))\n')
  compile(entry,str(job/'entry.py'),'exec');(job/'entry.py').write_text(entry)
  setup=json.loads((source/'setup.json').read_text());setup['variant']=policy
  cmd=setup['command'];cmd[5]=str(job/'entry.py');cmd[cmd.index('--out')+1]=str(job/'full')
  setup.update(neural_birth_completion=dict(model='UniDepthV2vits14',checkpoint='HF038c238f06c87b6c2f5b3749fd51fbf442b1f218',mode=policy,noise='25% relative floor, plus measured logMAD for stereo alignment; heuristic, not calibrated',confidence='best half of predicted scale-invariant logerror ranking; lower is better',alignment='none' if policy=='mono_raw' else 'current stereo pixels stride8, at least30, logMAD<.25, scale.5..2',target_depth='original stereo-only maps; existing stereo birth pixels and precisions untouched'),timing='fresh UniDepth in each camera birth-prior load plus cachedSPCT3 BA; excludes SPCT3 inference')
  setup['source_sha256'].update({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (job/'entry.py',H/'birth_completion.py')})
  setup['neural_birth_completion']['checkpoint_sha256']=hashlib.sha256((H/'depth-models/unidepth-vits/model.safetensors').read_bytes()).hexdigest()
  (job/'setup.json').write_text(json.dumps(setup,indent=2));manifest[case+'/'+policy]=setup
(H/'completion-prepared.json').write_text(json.dumps(manifest,indent=2));print('Prepared4 birth-completion variants')
