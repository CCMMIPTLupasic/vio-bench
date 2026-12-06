"""Completion hook: waits for event/collector exit, then verifies final delivery."""
import hashlib,json,os,select,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'


def wait():
 deadline=json.loads((D/'grant.json').read_text())['deadline_unix']+120
 queue=select.kqueue();fd=os.open(D,os.O_RDONLY)
 queue.control([select.kevent(fd,filter=select.KQ_FILTER_VNODE,flags=select.KQ_EV_ADD|select.KQ_EV_CLEAR,fflags=select.KQ_NOTE_WRITE)],0,0)
 try:
  while not (D/'stage-complete.json').exists():
   if time.time()>deadline:raise TimeoutError('Completion stream did not deliver finalevent')
   queue.control(None,8,max(0,deadline-time.time()))
 finally:queue.close();os.close(fd)
 # The collector writes stage-complete before its last publication callback.
 # Wait for the actual process exit so report bytes cannot change after upload.
 p=subprocess.run(['pgrep','-f','tools/depth_mechanism_ablation/listen.py'],capture_output=True,text=True)
 for pid in map(int,p.stdout.split()):
  if pid in (os.getpid(),os.getppid()):continue
  q=select.kqueue()
  try:
   q.control([select.kevent(pid,filter=select.KQ_FILTER_PROC,flags=select.KQ_EV_ADD|select.KQ_EV_ONESHOT,fflags=select.KQ_NOTE_EXIT)],0,0)
   if not q.control(None,1,max(0,deadline-time.time())):raise TimeoutError('Collector finalpublication did not finish')
  except ProcessLookupError:pass
  finally:q.close()


def main():
 assert (D/'stage-complete.json').exists();assert not (D/'FINAL.json').exists()
 (D/'FINALIZING.json').write_text(json.dumps(dict(start_unix=time.time())))
 audit='''from pathlib import Path
import json,os,subprocess,time
h=Path.home()/'vb/depth-mechanism-ablation-20261205';env=dict(os.environ);env.update(json.loads((h/'driver-env.json').read_text())['environment'])
text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,env=env);rows=[]
for line in text.splitlines():
 pid,memory=line.split(',');pid=int(pid)
 try:args=subprocess.check_output(['ps','-p',str(pid),'-o','args='],text=True)
 except subprocess.CalledProcessError:continue
 rows.append(dict(pid=pid,memory_MiB=float(memory),belongs_to_stage='vio-mechanism-andrey-20261205' in args or 'depth-mechanism-ablation-20261205' in args))
assert not any(r['belongs_to_stage'] for r in rows),rows
print(json.dumps(dict(checked_unix=time.time(),our_GPU_children_remaining=0,active_GPU_processes=rows)))
'''
 p=subprocess.run(['ssh','-o','ConnectTimeout=12','gpu','python3 -'],input=audit,capture_output=True,text=True,check=True,timeout=40)
 (D/'final-GPU-audit.json').write_text(p.stdout)
 (D/'final-source-SHA256.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'tools/depth_mechanism_ablation').glob('*.py')},indent=2))
 subprocess.run([sys.executable,'-u',str(R/'tools/depth_mechanism_ablation/update.py')],cwd=R,check=True,timeout=420)
 a=json.loads((D/'analysis.json').read_text());status=json.loads((D/'report-status.json').read_text())
 assert status.get('bibaboba_verified') and not status.get('kg_error') and not status.get('delivery_error'),status
 assert len(a['checks'])==len(a['runs']) and any(r.get('control_reproduced') for r in a['checks'])
 files=[R/'results/baseline-suite-20261127/report.html',D/'analysis.json',D/'prepared.json',D/'input-audit.json' if (D/'input-audit.json').exists() else D/'gpu/input-audit.json',D/'historical-diagnostic.json',D/'final-GPU-audit.json',D/'final-source-SHA256.json']
 files += [D/name for name in ('clearml-audit.json','prior-information.json','temporal-diagnostic.json','initialization-source-audit.json','preview.json')]
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name='depth-mechanism/report/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
 task.add_tags(['report-only','review-draft','depth-mechanism-ablation','CPU-only'])
 task.connect(dict(grant=a['grant'],primary_completed=a['primary_completed'],fulls=len(a['runs']),smokes=a['smokes'],packet_checks=a['packet_checks'],scope='Final report,not newinference. PrimaryoneSE3scale1; oracleScale onlydiagnostic; cachedSPCT3 timing excludes frontend.'))
 for file in files:task.upload_artifact(file.name,artifact_object=str(file),wait_on_upload=True)
 task.mark_completed();task.close();verified=Task.get_task(task_id=task.id)
 expected={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files};artifacts={k:dict(hash=v.hash,size=v.size) for k,v in verified.artifacts.items()}
 assert verified.status=='completed' and expected.keys()<=artifacts.keys()
 for name,sha in expected.items():assert artifacts[name]['hash']==sha
 card=dict(id=task.id,url=f'https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{task.id}/output/log',status=verified.status,artifacts=artifacts,verified_SHA256=expected)
 (D/'final-report-task.json').write_text(json.dumps(card,indent=2))
 remote='/home/bibaboba/projects/vio-bench';transport='ssh -o ProxyCommand=none -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=2'
 subprocess.run(['rsync','--timeout=20','--partial','-a','-e',transport,'--exclude','archives','--exclude','runtime','--exclude','.*',str(D)+'/',f'bibaboba-vm:{remote}/results/depth-mechanism-ablation-20261205/'],check=True,timeout=60)
 registry=Path.home()/'.codex/exp-reports/registry.md';lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
 outcome='; '.join(c+':'+','.join(f'{v}={m:.3f}' for v,m in p['APE_m'].items()) for c,p in a['paired'].items())
 lines[hits[0]]=f'| vio-bench-online-baselines | {R} | results/baseline-suite-20261127/report.html; bibaboba samepath; clearml://{task.id}; Paperclip excluded | 2026-12-05 | Mechanismablation {a["primary_completed"]}/7primary,{len(a["runs"])}full; {outcome}; commonGT,scale1,cachedSPCT3,resources/draft. |'
 registry.write_text('\n'.join(lines)+'\n')
 result=dict(completed_unix=time.time(),status='complete' if a['primary_completed']==7 and not a['errors'] else 'partial',primary_completed=a['primary_completed'],primary_expected=7,fulls=len(a['runs']),smokes=a['smokes'],errors=a['errors'],paired=a['paired'],packet_checks=a['packet_checks'],report_card=card['url'],report_SHA256=expected['report.html'],bibaboba_verified=True,KG=status['kg_lint'],our_GPU_children_remaining=0,Paperclip='excluded by user')
 (D/'FINAL.json').write_text(json.dumps(result,indent=2))
 subprocess.run(['rsync','-a','-e',transport,str(D/'FINAL.json'),f'bibaboba-vm:{remote}/results/depth-mechanism-ablation-20261205/'],check=True,timeout=40)
 print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
 if '--wait' in sys.argv:wait()
 main()
