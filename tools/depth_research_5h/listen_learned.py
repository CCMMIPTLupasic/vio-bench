"""Collect each finished learned probe through the completion stream."""
import hashlib,json,os,subprocess,tarfile
from pathlib import Path
from listen import SSH,D
ledger=[]
root_name='learned'+('_'+os.environ['VIO_PROBE_ATTEMPT'] if os.environ.get('VIO_PROBE_ATTEMPT') else '')
child=subprocess.Popen(SSH+['tail -n +1 --follow=name --retry ~/vb/depth-research-5h-20261204/events.jsonl'],stdout=subprocess.PIPE,text=True)
try:
 for line in child.stdout:
  try:e=json.loads(line)
  except json.JSONDecodeError:continue
  if e['type']=='learned_stage_finished' and e.get('root_name','learned')==root_name:
   (D/(root_name+'-stage-complete.json')).write_text(json.dumps(e));break
  if e['type']!='learned_job_finished':continue
  if e.get('root_name','learned')!=root_name:continue
  case,model=e['case'],e['model'];assert case in ('m3ed','terrasentia','rosario','park','garden') and model in ('ffs','unidepth')
  archive=D/'archives'/f'{root_name}-{case}-{model}.tar.gz';archive.parent.mkdir(exist_ok=True)
  extra=' depth_reference' if root_name=='learned_reference' else ''
  with archive.open('wb') as f:subprocess.run(SSH+[f'tar -czf - -C ~/vb/depth-research-5h-20261204 {root_name}/{case}/{model}'+extra],stdout=f,check=True,timeout=180)
  with tarfile.open(archive) as tar:tar.extractall(D/'gpu',filter='data')
  path=D/'gpu'/root_name/case/model/'result.json'
  if e['result_exists']:assert hashlib.sha256(path.read_bytes()).hexdigest()==e['result_sha256']
  ledger.append(dict(e,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest()));(D/(root_name+'-collection-ledger.json')).write_text(json.dumps(ledger,indent=2))
  print('COLLECTED',case,model,flush=True)
finally:child.terminate()
