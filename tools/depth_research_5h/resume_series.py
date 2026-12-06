"""Resume fixed jobs with two CPU supervisors; GPU child work stays serial.

One supervisor can upload completed artifacts while the other uses the GPU.
Only the GPU child interval holds the estimator lock, released after child exit.
"""
import concurrent.futures,hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-900
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
guard=threading.Lock();ledger=[]
def event(row):
 with guard:
  with (H/'events_resume.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
  ledger.append(row);(H/'resume-ledger.json').write_text(json.dumps(ledger,indent=2))
policies=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only')
pairs=[(case,policy) for case in ('m3ed','terrasentia') for policy in policies]
pairs += [(case,policy) for case in ('rosario','park','garden') for policy in ('metric_consensus','point_budget','birth_only')]
def run(pair):
 case,policy=pair
 for mode in ('smoke','full'):
  if time.time()>=deadline or (H/'STOP_RESUME').exists():return
  out=H/'jobs'/case/policy/mode
  if (out/'result.json').exists():continue
  # Earlier genuine technical failures remain separate, never overwritten.
  if (out/'error.txt').exists():return
  row=dict(case=case,policy=policy,mode=mode)
  with (H/(case+'-'+policy+'-'+mode+'.log')).open('w') as log:
   proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),case,policy,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=proc.wait(timeout=max(1,min(6600,grant['deadline_unix']-time.time()-120)))
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
  path=out/'result.json';row.update(exit_code=rc,result_exists=path.exists())
  if path.exists():row['result_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
  event(dict(type='job_finished',**row))
  if rc:return
# Wait on the old scheduler's actual completion marker, not a guessed delay.
while not (H/'COMPLETE.json').exists():
 if time.time()>=deadline:sys.exit('Deadline before scheduler handover')
 time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(run,pairs))
r=dict(status='deadline' if time.time()>=deadline else 'done',jobs=len(ledger),GPU_work_serial=True,artifact_upload_can_overlap=True)
(H/'RESUME_COMPLETE.json').write_text(json.dumps(r));event(dict(type='stage_finished',**r))
