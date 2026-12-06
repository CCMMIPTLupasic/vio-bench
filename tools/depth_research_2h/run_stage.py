"""Bounded renewed2h queue: six missing fulls, then paired Terra sensitivities."""
import concurrent.futures,hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
H=Path(__file__).resolve().parent;g=json.loads((H/'grant.json').read_text());deadline=g['deadline_unix']-g['GPU_reserve_s']
assert not (H/'stage.json').exists(),'Never duplicate active stage'
(H/'stage.json').write_text(json.dumps(dict(start_unix=time.time(),grant=g,our_GPU_serial=True,artifact_upload_can_overlap=True)))
(H/'series.pid').write_text(str(os.getpid()));env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
guard=threading.Lock();ledger=[]
def event(row):
 with guard:
  with (H/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
  ledger.append(row);(H/'ledger.json').write_text(json.dumps(ledger,indent=2))
def pair(case,variant):
 for mode in ('smoke','full'):
  if time.time()>=deadline or (H/'STOP').exists():return False
  out=H/'jobs'/case/variant/mode
  assert not out.exists(),'Preserve earlier attempt: '+str(out)
  row=dict(case=case,policy=variant,mode=mode)
  with (H/(case+'-'+variant+'-'+mode+'.log')).open('w') as log:
   child=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),case,variant,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=max(1,min(6600,g['deadline_unix']-time.time()-120)))
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait();rc=124
  result=out/'result.json';row.update(exit_code=rc,result_exists=result.exists())
  if result.exists():row['result_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
  event(dict(type='job_finished',**row))
  if rc or not result.exists():return False
 return True
try:
 primary=[(case,policy) for policy in ('metric_consensus','point_budget','birth_only') for case in ('park','garden')]
 with concurrent.futures.ThreadPoolExecutor(2) as pool:success=list(pool.map(lambda p:pair(*p),primary))
 (H/'PRIMARY_COMPLETE.json').write_text(json.dumps(dict(successes=sum(success),total=6)))
 # A pair of full Terra runs must have a plausible remaining slot before launch.
 for seed in (1,2):
  if not all(success) or deadline-time.time()<1200 or (H/'STOP').exists():break
  while not (H/'NN_READY.json').exists() and time.time()<deadline-1200:time.sleep(2)
  if not (H/'NN_READY.json').exists():break
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
   list(pool.map(lambda family:pair('terrasentia',f'{family}_seed{seed}'),('all','mono_raw')))
finally:
 r=dict(status='deadline' if time.time()>=deadline else 'done',jobs=len(ledger),failures=sum(bool(x.get('exit_code')) for x in ledger));(H/'COMPLETE.json').write_text(json.dumps(r));event(dict(type='stage_finished',**r))
