"""One bounded technical retry after the already admitted optional job."""
import concurrent.futures,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;g=json.loads((H/'grant.json').read_text());deadline=g['deadline_unix']-g['GPU_reserve_s']
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
assert not (H/'RETRY_STARTED.json').exists();(H/'RETRY_STARTED.json').write_text(json.dumps(dict(start_unix=time.time())))
events=H/'retry-events.jsonl';events.touch(exist_ok=False)
import threading
guard=threading.Lock();ledger=[]
def event(row):
 with guard:
  with events.open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
  ledger.append(row)
def pair(family,seed):
 variant=f'{family}_seed{seed}_retry'
 for mode in ('smoke','full'):
  if time.time()>=deadline:return False
  out=H/'jobs/terrasentia'/variant/mode;assert not out.exists()
  with (H/f'terrasentia-{variant}-{mode}.log').open('w') as log:
   p=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),'terrasentia',variant,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=p.wait(timeout=max(1,g['deadline_unix']-time.time()-120))
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait();rc=124
  result=out/'result.json';row=dict(type='job_finished',case='terrasentia',policy=variant,mode=mode,exit_code=rc,result_exists=result.exists())
  if result.exists():row['result_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
  event(row)
  if rc or not result.exists():return False
 return True
try:
 while not (H/'OPTIONAL_COMPLETE.json').exists() and time.time()<deadline-1050:time.sleep(2)
 for seed in (1,2):
  if deadline-time.time()<1050:break
  with concurrent.futures.ThreadPoolExecutor(2) as pool:success=list(pool.map(lambda f:pair(f,seed),('all','mono_raw')))
  if not all(success):break
finally:
 row=dict(type='retry_finished',jobs=len(ledger),failures=sum(bool(r.get('exit_code')) for r in ledger));(H/'RETRY_COMPLETE.json').write_text(json.dumps(row));event(row)
