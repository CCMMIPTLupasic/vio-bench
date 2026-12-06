"""Complete unchanged planned variants after the original operator cutoff."""
import json,os,subprocess,sys,time
from pathlib import Path
from finish_stage import wait
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'
wait()  # completion file and actual old collector exit, not a status loop
stage=D/'stage-complete.json';assert stage.exists();stage.rename(D/'stage-complete-phase2.json')
code='''from pathlib import Path
import json,os,subprocess
h=Path("/dev/shm/vio-sparse-stereo-andrey-20261205/experiment")
p=h/"jobs/m3ed/native_r1/full/result.json";r=json.loads(p.read_text());assert abs(r["methods"]["heading"]["common_gt_ape_se3_m"]-22.183764531881867)<2e-5
source=(h/"run.py").read_text().replace("'native'","'native_r1'")
for old,new in (("'stage.json'","'stage-r3.json'"),("'events.jsonl'","'events-r3.jsonl'"),("'COMPLETE.json'","'COMPLETE-r3.json'")):source=source.replace(old,new)
source=source.replace(";assert not out.exists()","\\n  if (out/'result.json').exists():continue\\n  assert not out.exists()")
old="len(rows)==8 and all(not r.get('exit_code') for r in rows)"
new="all((H/'jobs/m3ed'/v/'full/result.json').exists() for v in ('native_r1','common_sgbm','common_sparse','sparse_fill'))"
assert old in source;source=source.replace(old,new)
compile(source,str(h/"run-r3.py"),"exec");(h/"run-r3.py").write_text(source)
assert not (h/"queue-r3.pid").exists();(h/"events-r3.jsonl").touch()
env=dict(os.environ);env.update(json.loads((h/"driver-env.json").read_text())["environment"])
with (h/"queue-r3.log").open("w") as f:child=subprocess.Popen(["/home/andreyostanin/mamba/envs/leap/bin/python","-u",str(h/"run-r3.py")],cwd=h,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(h/"queue-r3.pid").write_text(str(child.pid));print(json.dumps(dict(pid=child.pid,remaining_only=True)))
'''
code=code.replace('\\n','\n') if False else code
p=subprocess.run(['ssh','-o','ConnectTimeout=12','-o','IPQoS=none','gpu','/home/andreyostanin/mamba/envs/leap/bin/python -'],input=code,capture_output=True,text=True,check=True,timeout=40)
(D/'continuation-launch.json').write_text(p.stdout);print('CONTINUATION',p.stdout,flush=True)
env=dict(os.environ,VIO_EVENT_FILE='events-r3.jsonl')
with (D/'collector-r3.log').open('w') as log:collector=subprocess.Popen([sys.executable,'-u',str(R/'tools/m3ed_sparse_stereo/listen.py')],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
with (D/'finalize.log').open('w') as log:finalizer=subprocess.Popen([sys.executable,'-u',str(R/'tools/m3ed_sparse_stereo/finish_stage.py'),'--wait'],cwd=R,stdout=log,stderr=subprocess.STDOUT)
deadline=json.loads((D/'grant.json').read_text())['deadline_unix']+300
rc=finalizer.wait(timeout=max(1,deadline-time.time()));assert rc==0,(D/'finalize.log').read_text()[-5000:]
print((D/'FINAL.json').read_text(),flush=True)
