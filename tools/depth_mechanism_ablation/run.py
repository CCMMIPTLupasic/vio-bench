"""Serial GPU work with completion events, bounded dependency waits and uploads."""
import concurrent.futures,hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
H=Path(__file__).resolve().parent;g=json.loads((H/'grant.json').read_text());deadline=g['deadline_unix']-g['GPU_reserve_s']
assert (H/'INPUT_AUDIT_OK.json').exists() and (H/'CPU_CONTRACTS_OK.json').exists()
assert not (H/'stage.json').exists();(H/'stage.json').write_text(json.dumps(dict(start_unix=time.time(),GPU_serial=True,artifact_upload_can_overlap=True)))
(H/'series.pid').write_text(str(os.getpid()));env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
guard=threading.Lock();ledger=[]
def event(row):
 with guard:
  row=dict(time_unix=time.time(),**row)
  with (H/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  ledger.append(row);(H/'ledger.json').write_text(json.dumps(ledger,indent=2))
def pair(case,variant):
 if variant.startswith('mono_'):
  while not (H/'NN_READY.json').exists() and time.time()<deadline-60:time.sleep(2)
  if not (H/'NN_READY.json').exists():return False
 for mode in ('smoke','full'):
  if time.time()>=deadline or (H/'STOP').exists():return False
  out=H/'jobs'/case/variant/mode;assert not out.exists()
  with (H/f'{case}-{variant}-{mode}.log').open('w') as log:
   child=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),case,variant,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=max(1,g['deadline_unix']-time.time()-120))
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait();rc=124
  result=out/'result.json';row=dict(type='job_finished',case=case,policy=variant,mode=mode,exit_code=rc,result_exists=result.exists())
  if result.exists():row['result_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
  event(row)
  if rc or not result.exists():return False
 return True
try:
 controls=[('m3ed','native'),('terrasentia','native_s0')]
 with concurrent.futures.ThreadPoolExecutor(2) as pool:success=list(pool.map(lambda p:pair(*p),controls))
 if all(success):
  primary=[('m3ed','range_only'),('terrasentia','mono_both_s0'),('m3ed','geometry_first'),('terrasentia','mono_init_s0'),('terrasentia','mono_prior_s0')]
  with concurrent.futures.ThreadPoolExecutor(2) as pool:success+=list(pool.map(lambda p:pair(*p),primary))
 (H/'PRIMARY_COMPLETE.json').write_text(json.dumps(dict(successes=sum(success),expected=7)))
 if all(success) and len(success)==7 and deadline-time.time()>=2400:
  with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(lambda v:pair('terrasentia',v+'_s1'),('native','mono_both','mono_init','mono_prior')))
finally:
 row=dict(type='stage_finished',jobs=len(ledger),failures=sum(bool(r.get('exit_code')) for r in ledger),GPU_deadline_unix=deadline,status='deadline' if time.time()>=deadline else 'done')
 (H/'COMPLETE.json').write_text(json.dumps(row));event(row)
