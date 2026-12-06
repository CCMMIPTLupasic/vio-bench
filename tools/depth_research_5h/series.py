"""Bounded autonomous research queue; every finished job emits a durable event."""
import fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-15*60
assert not (H/'stage.json').exists(),'Preserve earlier stage'
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment'])
(H/'stage.json').write_text(json.dumps(dict(deadline_unix=deadline,grant=grant,model_polling=False)))
(H/'series.pid').write_text(str(os.getpid()));ledger=[]
def event(payload):
    with (H/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**payload))+'\n')
def busy():
    return bool(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],env=env,text=True,timeout=10).strip())
policies=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only')
jobs=[(case,policy) for case in ('m3ed','terrasentia') for policy in policies]
jobs += [(case,policy) for case in ('rosario','park','garden') for policy in ('metric_consensus','point_budget','birth_only')]
try:
 for case,policy in jobs:
    for mode in ('smoke','full'):
        row=dict(case=case,policy=policy,mode=mode)
        if (H/'STOP').exists() or time.time()>=deadline:break
        (H/'state.json').write_text(json.dumps(dict(status='waiting for free GPU',**row)))
        with (Path.home()/'vb/.gpu-estimator.lock').open('a') as lock:
            acquired=False
            while time.time()<deadline and not (H/'STOP').exists():
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True;break
                except BlockingIOError:time.sleep(10)
            if not acquired:break
            while busy() and time.time()<deadline and not (H/'STOP').exists():time.sleep(15)
            if time.time()>=deadline or (H/'STOP').exists():break
            (H/'state.json').write_text(json.dumps(dict(status='running',**row)))
            with (H/(case+'-'+policy+'-'+mode+'.log')).open('w') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),case,policy,mode],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:rc=proc.wait(timeout=min(3300 if mode=='full' else 900,max(1,grant['deadline_unix']-time.time()-120)))
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
        result=H/'jobs'/case/policy/mode/'result.json';row.update(exit_code=rc,result_exists=result.exists())
        if result.exists():row['result_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
        ledger.append(row);(H/'ledger.json').write_text(json.dumps(ledger,indent=2));event(dict(type='job_finished',**row))
        if rc or not row['result_exists']:
            err=H/'jobs'/case/policy/mode/'error.txt';text=err.read_text() if err.exists() else ''
            if any(s in text for s in ('CUDA driver','Driver/library','CUDA initialization','No space left','cudaGetDeviceCount')):raise RuntimeError('Global runtime failure; preserve partial jobs')
            break
except Exception:
    (H/'series-error.txt').write_text(traceback.format_exc())
finally:
    status='deadline' if time.time()>=deadline else ('technical_failure' if (H/'series-error.txt').exists() else 'done')
    r=dict(status=status,jobs=len(ledger),failures=sum(bool(x['exit_code']) for x in ledger));(H/'COMPLETE.json').write_text(json.dumps(r));(H/'state.json').write_text(json.dumps(r));event(dict(type='stage_finished',**r))
