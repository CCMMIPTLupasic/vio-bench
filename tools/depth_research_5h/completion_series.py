"""Registered neural birth-completion jobs; serial GPU via child-owned lock."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-900
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
ledger=[]
def event(row):
 with (H/'events_completion.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
 ledger.append(row);(H/'completion-ledger.json').write_text(json.dumps(ledger,indent=2))
for case in ('m3ed','terrasentia'):
 for policy in ('mono_raw','mono_stereo'):
  for mode in ('smoke','full'):
   if time.time()>deadline:break
   row=dict(case=case,policy=policy,mode=mode)
   with (H/(case+'-'+policy+'-'+mode+'.log')).open('w') as log:
    proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),case,policy,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:rc=proc.wait(timeout=max(1,min(6600,grant['deadline_unix']-time.time()-120)))
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
   path=H/'jobs'/case/policy/mode/'result.json';row.update(exit_code=rc,result_exists=path.exists())
   if path.exists():row['result_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
   event(dict(type='job_finished',**row))
   if rc:break
event(dict(type='stage_finished',jobs=len(ledger),status='deadline' if time.time()>deadline else 'done'))
