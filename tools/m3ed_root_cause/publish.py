"""Finalize this bounded local research stage, without starting more experiments."""
import hashlib,json,shutil,subprocess,sys,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 a=json.loads((OUT/'analysis.json').read_text());assert a['registered_diagnostics']==48
 source=OUT/'source';source.mkdir(exist_ok=True)
 for p in (ROOT/'tools/m3ed_root_cause').iterdir():
  if p.is_file():shutil.copy2(p,source/p.name)
 inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
 for name in ('method-input.npz','evaluation-only.npz'):shutil.copy2(ROOT/'results/m3ed-sparse-stereo-20261205/runtime'/name,inputs/name)
 for name in ('video-frame-map.csv','video-export-result.json'):shutil.copy2(ROOT/'results/baseline-suite-20261127/m3ed-error-components/inputs'/name,inputs/name)
 hashes={str(p.relative_to(ROOT)):sha(p) for p in source.iterdir() if p.is_file()};(OUT/'source-SHA256.json').write_text(json.dumps(hashes,indent=2))
 archive=OUT/'results.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for p in sorted(OUT.iterdir()):
   if p==archive or p.suffix=='.mp4' or p.name in ('report-task.json','FINAL.json','bibaboba-receipt.json'):continue
   tar.add(p,arcname=p.name)
 preview=json.loads((OUT/'preview.json').read_text()) if (OUT/'preview.json').exists() else dict(status='unverified',reason='LocalChromium failedMachPort; no successful fallback receipt')
 preview_passed=bool(preview.get('checks')) and all(r.get('status')=='passed' for r in preview.get('checks',[]))
 from clearml import Task
 task=Task.init(project_name='vio-bench',task_name='m3ed/rootcause/report/20261206',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
 (OUT/'report-task-started.json').write_text(json.dumps(dict(id=task.id)))
 task.add_tags(['CPU-only','rootcause','report-only','review-draft','no-new-GPU'])
 task.connect(dict(scope='Local48diagnostics on8savedwindows; originalCUDA/fullVO NOT run. SeparateGT-assistedCPU proxies from actualtrajectory metrics.',grant=a['grant'],limitations=a['limitations'],preview_passed=preview_passed))
 report=ROOT/'results/baseline-suite-20261127';files=[report/'report.html',report/'topic-full.html',report/'vio-results-by-dataset-20261128.pdf',OUT/'analysis.json',OUT/'setup.json',archive,OUT/'preview.json',OUT/'source-SHA256.json',OUT/'grant.json',OUT/'ride-h264.mp4']
 for p in files:task.upload_artifact(p.name,artifact_object=str(p),wait_on_upload=True)
 task.mark_completed();task.close();readback=Task.get_task(task_id=task.id);assert readback.status=='completed'
 expected={p.name:sha(p) for p in files}
 for name,value in expected.items():assert readback.artifacts[name].hash==value
 card=dict(id=task.id,url=f'https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{task.id}/output/log',status=readback.status,verified_SHA256=expected)
 (OUT/'report-task.json').write_text(json.dumps(card,indent=2))
 subprocess.run(['python3',str(ROOT/'tools/m3ed_root_cause/transfer.py')],check=True,cwd=ROOT,timeout=240)
 receipt=json.loads((OUT/'bibaboba-receipt.json').read_text());assert receipt['status']=='verified'
 final=dict(status='complete',research_complete=True,completed_unix=time.time(),diagnostics=48,GPU_work=False,original_CUDA_run=False,
   report_card=card['url'],report_SHA256=expected['report.html'],PDF_SHA256=expected['vio-results-by-dataset-20261128.pdf'],
   bibaboba_verified=True,preview_passed=preview_passed,preview_scope=preview.get('scope'),physical_depth_origin='not uniquely identified; question remains open',
   source='Same8savedwindows,7moving,n1; no new model or tracker inference beyond CPU image-LK proxy',Paperclip='excluded by user')
 (OUT/'FINAL.json').write_text(json.dumps(final,indent=2))
 registry=Path('/Users/higz/.codex/exp-reports/registry.md');lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
 lines[hits[0]]=f'| vio-bench-online-baselines | {ROOT} | results/baseline-suite-20261127/report.html; PDF updated; bibaboba samepath; clearml://{task.id}; Paperclip excluded | 2026-12-06 | M3EDrootcause48CPUdiagnostics: correspondence composition+depth bias+confidence path; originalCUDA notrun,n1,draft. All397methodoutputs retained. |';registry.write_text('\n'.join(lines)+'\n')
 print(json.dumps(final,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
