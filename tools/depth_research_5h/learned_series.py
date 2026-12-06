"""Serial model feasibility jobs, sharing lock and fixed user deadline."""
import fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-900
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment'])
env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONPATH=':'.join([str(H),str(H/'private-deps')]))
signal.signal(signal.SIGALRM,lambda *_:sys.exit('Research deadline'));signal.alarm(max(1,int(deadline-time.time())))
ledger=[]
attempt=os.environ.get('VIO_PROBE_ATTEMPT','')
root_name='learned'+('_'+attempt if attempt else '')
def event(row):
 with (H/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
models=os.environ.get('VIO_PROBE_MODELS','ffs' if attempt else 'ffs,unidepth').split(',')
cases=os.environ.get('VIO_PROBE_CASES','m3ed,terrasentia,rosario,park,garden').split(',')
assert all(m in ('ffs','unidepth') for m in models)
assert all(c in ('m3ed','terrasentia','rosario','park','garden') for c in cases)
for model in models:
 for case in cases:
  if time.time()>deadline:break
  row=dict(case=case,model=model,root_name=root_name)
  with (Path.home()/'vb/.gpu-estimator.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if time.time()>deadline:break
   while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],env=env,text=True).strip():
    admission=json.loads((H/'resource-admission.json').read_text()) if (H/'resource-admission.json').exists() else {}
    if admission.get('allow_foreign'):
     free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],env=env,text=True).splitlines()[0])
     if free>=max(3072,admission['min_free_MiB']):break
    time.sleep(10)
   out=H/root_name/case/model;out.mkdir(parents=True,exist_ok=True)
   with (out/'process.log').open('w') as log:
    proc=subprocess.Popen([sys.executable,str(H/'child_guard.py'),sys.executable,'-u',str(H/'learned_probe.py'),model,case],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:rc=proc.wait(timeout=max(1,min(600,deadline-time.time())))
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
  path=out/'result.json';row.update(exit_code=rc,result_exists=path.exists())
  if path.exists():row['result_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
  ledger.append(row);(H/(root_name+'-ledger.json')).write_text(json.dumps(ledger,indent=2));event(dict(type='learned_job_finished',**row))
  # A dependency/model error generalizes to all datasets; fix before retrying it.
  if rc:break
(H/(root_name+'-complete.json')).write_text(json.dumps(ledger,indent=2));event(dict(type='learned_stage_finished',root_name=root_name,jobs=len(ledger)))
