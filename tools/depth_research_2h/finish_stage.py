"""Final reviewable delivery after both completion events, without GPU work."""
import hashlib,json,os,select,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'


def wait():
 deadline=json.loads((D/'grant.json').read_text())['deadline_unix']+120
 queue=select.kqueue();fd=os.open(D,os.O_RDONLY)
 queue.control([select.kevent(fd,filter=select.KQ_FILTER_VNODE,flags=select.KQ_EV_ADD|select.KQ_EV_CLEAR,fflags=select.KQ_NOTE_WRITE)],0,0)
 try:
  while not all((D/f).exists() for f in ('retry-complete.json','missing-reasons-complete.json')):
   if time.time()>deadline:raise TimeoutError('Completion collector did not deliver required final events')
   queue.control(None,8,max(0,deadline-time.time()))
 finally:queue.close();os.close(fd)


def main():
 assert all((D/f).exists() for f in ('retry-complete.json','missing-reasons-complete.json'))
 assert not (D/'FINAL.json').exists(),'Preserve earlier final delivery'
 audit='''import json,os,subprocess
from pathlib import Path
h=Path.home()/'vb/depth-research-2h-20261205';env=dict(os.environ);env.update(json.loads((h/'driver-env.json').read_text())['environment'])
nv=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,env=env)
gpu=[]
for line in nv.splitlines():
 pid,memory=line.split(',');pid=int(pid)
 try:args=subprocess.check_output(['ps','-p',str(pid),'-o','args='],text=True).strip()
 except subprocess.CalledProcessError:continue
 gpu.append(dict(pid=pid,memory_MiB=float(memory),belongs_to_this_stage='vio-depth2h-andrey-20261205' in args or 'depth-research-2h-20261205' in args))
assert not any(r['belongs_to_this_stage'] for r in gpu),gpu
print(json.dumps(dict(stage_GPU_children_remaining=0,active_GPU_processes=gpu,checked_unix=__import__('time').time())))
'''
 p=subprocess.run(['ssh','-o','ConnectTimeout=12','gpu','python3 -'],input=audit,text=True,capture_output=True,check=True,timeout=40)
 (D/'final-GPU-audit.json').write_text(p.stdout)
 sources={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'tools/depth_research_2h').glob('*.py')}
 (D/'final-code-SHA256.json').write_text(json.dumps(sources,indent=2))
 subprocess.run([sys.executable,'-u',str(R/'tools/depth_research_2h/update.py')],cwd=R,check=True,timeout=420)
 a=json.loads((D/'analysis.json').read_text());checks=json.loads((D/'independent-validation.json').read_text())
 assert a['primary_completed']==6 and len(a['sensitivity'])>=2 and checks['checked_fulls']==len(a['full_results'])
 assert len(list((D/'gpu/missing-reasons').glob('*/result.json')))==5
 report=R/'results/baseline-suite-20261127/report.html'
 artifacts=[report,D/'analysis.json',D/'independent-validation.json',D/'birth-coverage.json',D/'promotion-premise.json',D/'promotion-proxy.json',D/'final-GPU-audit.json',D/'final-code-SHA256.json']
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name='depth-research2h/report/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
 task.add_tags(['report-only','review-draft','CPU-only','depth-research-2h'])
 task.connect(dict(grant=a['grant'],completed_fulls=len(a['full_results']),verified_fulls=checks['checked_fulls'],paired_Terra_initializations=len(a['sensitivity']),scope='Final report artifact, not new inference. All experimental tasks retain original statuses. SameGT,oneSE3scale1; accelerometerOFF; cachedSPCT3 timing excludes frontend.'))
 for file in artifacts:task.upload_artifact(file.name,artifact_object=str(file),wait_on_upload=True)
 task.mark_completed();task.close()
 verified=Task.get_task(task_id=task.id);meta={name:dict(size=v.size,hash=v.hash) for name,v in verified.artifacts.items()}
 expected={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in artifacts}
 assert verified.status=='completed' and expected.keys()<=meta.keys()
 for name,sha in expected.items():assert meta[name]['hash']==sha,(name,meta[name],sha)
 card=dict(id=task.id,url=f'https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{task.id}/output/log',status=verified.status,artifacts=meta,verified_SHA256=expected)
 (D/'final-report-task.json').write_text(json.dumps(card,indent=2))
 # The card links the exact HTML above; the final callback must not silently
 # change that artifact. Rendering is deterministic for this section but the
 # older topic contains an update clock, so copy metadata without re-rendering.
 remote='/home/bibaboba/projects/vio-bench'
 subprocess.run(['rsync','-a','-e','ssh -o ProxyCommand=none -o ConnectTimeout=12','--exclude','archives','--exclude','runtime','--exclude','.*',str(D)+'/',f'bibaboba-vm:{remote}/results/depth-research-2h-20261205/'],check=True,timeout=180)
 receipt=json.loads((D/'report-status.json').read_text());assert receipt.get('bibaboba_verified') and not receipt.get('kg_error') and not receipt.get('delivery_error'),receipt
 assert hashlib.sha256(report.read_bytes()).hexdigest()==expected['report.html']
 registry=Path.home()/'.codex/exp-reports/registry.md';lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
 paired='; '.join(f'seed{r["seed"]}:{r["baseline_APE_m"]:.3f}->{r["neural_APE_m"]:.3f}m' for r in a['sensitivity'])
 lines[hits[0]]=f'| vio-bench-online-baselines | {R} | results/baseline-suite-20261127/report.html; bibaboba same path; clearml://{task.id}; Paperclip excluded by user | 2026-12-05 | +{len(a["full_results"])} full,{a["smokes"]} smoke;6/6ParkGarden; pointbudget Park0.389/Garden0.441m; Terra {paired}; M3ED farinit22.123m no gain;5CPUdepthgateaudits;allresources,commonGT,n1route,draft. |'
 registry.write_text('\n'.join(lines)+'\n')
 result=dict(completed_unix=time.time(),deadline_UTC=a['grant']['deadline_UTC'],fulls=len(a['full_results']),smokes=a['smokes'],primary='6/6',Terra_paired=a['sensitivity'],CPU_gate_audits=5,independently_checked_fulls=checks['checked_fulls'],report_card=card['url'],report_SHA256=expected['report.html'],bibaboba_verified=True,KG=receipt['kg_lint'],GPU_children_remaining=0,Paperclip='excluded by user')
 (D/'FINAL.json').write_text(json.dumps(result,indent=2))
 subprocess.run(['rsync','-a','-e','ssh -o ProxyCommand=none -o ConnectTimeout=12',str(D/'FINAL.json'),f'bibaboba-vm:{remote}/results/depth-research-2h-20261205/'],check=True,timeout=40)
 print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
 if '--wait' in sys.argv:wait()
 main()
