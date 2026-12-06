"""Bounded supplementary jobs sharing the existing estimator GPU lock."""
import fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-900
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment'])
signal.signal(signal.SIGALRM,lambda *_:sys.exit('Research deadline'))
signal.alarm(max(1,int(deadline-time.time())))
def event(row):
    with (H/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
ledger=[]
for policy in ('live_all','live_late'):
    for mode in ('smoke','full'):
        if time.time()>deadline:break
        row=dict(case='m3ed',policy=policy,mode=mode)
        with (Path.home()/'vb/.gpu-estimator.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if time.time()>deadline:break
            while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],env=env,text=True).strip():time.sleep(10)
            with (H/('m3ed-'+policy+'-'+mode+'.log')).open('w') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),'m3ed',policy,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:rc=proc.wait(timeout=max(1,min(3300,deadline-time.time())))
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
        path=H/'jobs/m3ed'/policy/mode/'result.json';row.update(exit_code=rc,result_exists=path.exists())
        if path.exists():row['result_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        ledger.append(row);(H/'aux-ledger.json').write_text(json.dumps(ledger,indent=2));event(dict(type='job_finished',**row))
        if rc:break
(H/'aux-complete.json').write_text(json.dumps(ledger,indent=2));event(dict(type='auxiliary_stage_finished',jobs=len(ledger)))
