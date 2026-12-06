"""Completion-driven collection with source/result hashes; no model polling."""
import os,hashlib,json,subprocess,sys,tarfile,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'
SSH=['ssh','-o','ConnectTimeout=12','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6','-o','IPQoS=none','gpu']


def collect(e):
 case,variant,mode=e['case'],e['policy'],e['mode'];assert case in ('m3ed','terrasentia') and mode in ('smoke','full');assert all(c.isalnum() or c=='_' for c in variant)
 code='''from pathlib import Path
import sys,tarfile
h=Path.home()/'vb/m3ed-sparse-stereo-20261205';p=h/'jobs'/CASE/VARIANT
roots=[p/MODE,p/'entry.py',p/'case.json',p/'setup.json',p/'temporal_depth_birth_only.py',p/'geometry_provider.py',p/'factorial.py',p/'adapter.py',p/'sparse_stereo.py',p/'stereo_matcher.py',h/(CASE+'-'+VARIANT+'-'+MODE+'.log')]
roots += [h/name for name in ('input-audit','input-audit.json','CPU-contracts.txt','INPUT_AUDIT_OK.json','NN_READY.json','plan.json','grant.json','driver-env.json','prepared.json','cpu-setup.json','helper-SHA256.json')]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for root in roots:
  for f in (root.rglob('*') if root.is_dir() else [root]):
   if f.is_file() and not f.is_symlink() and f.suffix in ('.json','.jsonl','.txt','.log','.csv','.npz','.py'):tar.add(f,arcname=str(f.relative_to(h)),recursive=False)
'''
 for k,v in dict(CASE=case,VARIANT=variant,MODE=mode).items():code=code.replace(k,repr(v))
 archive=D/'archives'/f'{case}-{variant}-{mode}.tar.gz';archive.parent.mkdir(exist_ok=True)
 with archive.open('wb') as out:subprocess.run(SSH+['python3 -'],input=code.encode(),stdout=out,check=True,timeout=240)
 target=D/'gpu';target.mkdir(exist_ok=True)
 with tarfile.open(archive) as tar:tar.extractall(target,filter='data')
 if e['result_exists']:assert hashlib.sha256((target/'jobs'/case/variant/mode/'result.json').read_bytes()).hexdigest()==e['result_sha256']
 return dict(e,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


def update():
 callback=R/'tools/m3ed_sparse_stereo/update.py'
 if callback.exists():
  try:
   with (D/'callback.log').open('a') as log:subprocess.run([sys.executable,'-u',str(callback)],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=420)
  except Exception:(D/'callback-last-error.txt').write_text(traceback.format_exc())


def main():
 file=D/'collection-ledger.json';rows=json.loads(file.read_text()) if file.exists() else [];done={(r['case'],r['policy'],r['mode']) for r in rows}
 until=json.loads((D/'grant.json').read_text())['deadline_unix']+300
 while time.time()<until:
  child=subprocess.Popen(SSH+['tail -n +1 --follow=name --retry ~/vb/m3ed-sparse-stereo-20261205/'+os.environ.get('VIO_EVENT_FILE','events.jsonl')],stdout=subprocess.PIPE,text=True)
  try:
   for line in child.stdout:
    try:e=json.loads(line)
    except json.JSONDecodeError:continue
    if e['type']=='stage_finished':
     (D/'stage-complete.json').write_text(json.dumps(e,indent=2));update();print('STAGE_FINISHED',e,flush=True);return
    if e['type']!='job_finished' or (e['case'],e['policy'],e['mode']) in done:continue
    for attempt in range(3):
     try:receipt=collect(e);break
     except Exception:
      (D/'collector-last-error.txt').write_text(traceback.format_exc())
      if attempt==2:raise
      time.sleep(10)
    rows.append(receipt);done.add((e['case'],e['policy'],e['mode']));file.write_text(json.dumps(rows,indent=2));print('COLLECTED',e['case'],e['policy'],e['mode'],flush=True);update()
  finally:
   child.terminate()
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  time.sleep(10)


if __name__=='__main__':main()
