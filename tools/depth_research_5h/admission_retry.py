"""Private output paths for interrupted, not-yet-started GPU jobs."""
import hashlib,json,os,signal,shutil,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-900
env=dict(os.environ);env.update(json.loads((H/'driver-env.json').read_text())['environment']);env['VIO_JOB_MANAGES_LOCK']='1'
ledger=[]
def event(row):
 with (H/'events_admission.jsonl').open('a') as f:f.write(json.dumps(dict(time_unix=time.time(),**row))+'\n')
 ledger.append(row);(H/'admission-ledger.json').write_text(json.dumps(ledger,indent=2))
for original,modes in [('metric_consensus',('smoke','full')),('point_budget',('smoke','full')),('mono_raw',('full',))]:
 policy=original+'_shared';src=H/'jobs/m3ed'/original;job=H/'jobs/m3ed'/policy;job.mkdir(exist_ok=True)
 for name in ('case.json','entry.py','temporal_depth_birth_only.py'):shutil.copyfile(src/name,job/name)
 setup=json.loads((src/'setup.json').read_text());setup['variant']=policy;setup['parent']=str(src/'setup.json');setup['command'][5]=str(job/'entry.py');setup['command'][setup['command'].index('--out')+1]=str(job/'full');setup['resource_admission']=json.loads((H/'resource-admission.json').read_text());(job/'setup.json').write_text(json.dumps(setup,indent=2))
 for mode in modes:
  if time.time()>deadline:break
  row=dict(case='m3ed',policy=policy,mode=mode)
  with (H/('m3ed-'+policy+'-'+mode+'.log')).open('w') as log:
   proc=subprocess.Popen([sys.executable,'-u',str(H/'job.py'),'m3ed',policy,mode],env=env,cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=proc.wait(timeout=max(1,min(6600,grant['deadline_unix']-time.time()-120)))
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait();rc=124
  path=job/mode/'result.json';row.update(exit_code=rc,result_exists=path.exists())
  if path.exists():row['result_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
  event(dict(type='job_finished',**row))
  if rc:break
event(dict(type='stage_finished',jobs=len(ledger),status='deadline' if time.time()>deadline else 'done'))
