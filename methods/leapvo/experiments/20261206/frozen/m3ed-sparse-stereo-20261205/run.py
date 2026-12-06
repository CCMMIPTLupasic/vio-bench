"""Bounded sequential jobs, verified CPU prerequisite, completion event stream."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;g=json.loads((H/'grant.json').read_text());deadline=g['deadline_unix']-g['GPU_reserve_s']
assert (H/'CPU_PROBE_OK.json').exists();assert not (H/'stage.json').exists()
(H/'stage.json').write_text(json.dumps(dict(start_unix=time.time(),GPU_serial=True)))
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1';rows=[]
def event(r):
 r=dict(time_unix=time.time(),**r);rows.append(r)
 with (H/'events.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
def pair(variant):
 for mode in ('smoke','full'):
  if time.time()>=deadline or (H/'STOP').exists():return False
  out=H/'jobs/m3ed'/variant/mode;assert not out.exists()
  with (H/f'm3ed-{variant}-{mode}.log').open('w') as log:
   child=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),'m3ed',variant,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=max(1,g['deadline_unix']-time.time()-120))
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait();rc=124
  result=out/'result.json';r=dict(type='job_finished',case='m3ed',policy=variant,mode=mode,exit_code=rc,result_exists=result.exists())
  if result.exists():r['result_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
  event(r)
  if rc or not result.exists():return False
  if variant=='native' and mode=='full':
   value=json.loads(result.read_text())['methods']['heading']['common_gt_ape_se3_m'];assert abs(value-22.183764531881867)<2e-5,('Native control reproduction failed',value)
 return True
try:
 success=[]
 for v in ('native','common_sgbm','common_sparse','sparse_fill'):
  ok=pair(v);success.append(ok)
  if not ok:break
finally:
 r=dict(type='stage_finished',jobs=len(rows),failures=sum(bool(r.get('exit_code')) for r in rows),GPU_deadline_unix=deadline,status='done' if len(rows)==8 and all(not r.get('exit_code') for r in rows) else 'partial')
 (H/'COMPLETE.json').write_text(json.dumps(r));event(r)
