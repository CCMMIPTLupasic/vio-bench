"""Archive local CPU results and mirror the established report without new runs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/scale-freeze-transfer-20261205'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    data=json.loads((OUT/'summary.json').read_text());assert len(data['runs'])==28
    assert all(r['prefix_invariant'] for r in data['runs'])
    assert json.loads((OUT/'preview.json').read_text())['metricsMatchSource']
    source=OUT/'source';source.mkdir(exist_ok=True)
    for p in (ROOT/'tools/scale_freeze_transfer').iterdir():
        if p.is_file():shutil.copy2(p,source/p.name)
    shutil.copy2(ROOT/'results/upstream-review-20261203/tools/scale_anchor/anchor_replay.py',source/'anchor_replay.py')
    capture=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_SHA256={p.name:sha(p) for p in source.iterdir() if p.is_file()},
        scope='Local CPU causal replay, no fresh inference, no GPU use; 28 preregistered arms, no GT selection',
        technical_history=['Initial anchor loader rejected blank failed stereo windows before any policy ran; filter absent measurements as in original source.',
                           'First report render used default Paperclip size cap; rerendered established local full report with preview_limit=False. Paperclip excluded.'])
    (OUT/'execution.json').write_text(json.dumps(capture,indent=2))
    archive=OUT/'results.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(OUT.iterdir()):
            if p==archive or p.name in ('report-task.json','FINAL.json'):continue
            tar.add(p,arcname=p.name)
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name='scale-freeze-transfer/report/20261205',task_type=Task.TaskTypes.data_processing,
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
    task.add_tags(['CPU-only','local-replay','report-only','review-draft','scale-freeze-transfer'])
    task.connect(capture)
    for row in data['runs']:
        task.get_logger().report_scalar('APE_SE3_scale1_m',row['case']+'/'+row['policy'],row['APE_m'],iteration=0)
    files=[OUT/'summary.json',OUT/'preregistered.json',OUT/'execution.json',OUT/'window-statistics.json',OUT/'preview.json',archive,
           ROOT/'results/baseline-suite-20261127/report.html',ROOT/'results/baseline-suite-20261127/topic-full.html']
    for f in files:task.upload_artifact(f.name,artifact_object=str(f),wait_on_upload=True)
    task.mark_completed();task.close();remote=Task.get_task(task_id=task.id)
    assert remote.status=='completed'
    hashes={f.name:sha(f) for f in files}
    for name,value in hashes.items():assert remote.artifacts[name].hash==value
    card=dict(id=task.id,url=f'https://app.clear.ml/projects/40c7bdbfac864dffb859c50394aaa69e/tasks/{task.id}/output/log',status=remote.status,verified_SHA256=hashes)
    (OUT/'report-task.json').write_text(json.dumps(card,indent=2))
    transport='ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -o IPQoS=none'
    remote_root='/home/bibaboba/projects/vio-bench'
    def run(args):return subprocess.run(args,check=True,text=True,capture_output=True,timeout=120)
    run(['ssh','-o','ConnectTimeout=12','bibaboba-vm','mkdir -p '+remote_root+'/results/scale-freeze-transfer-20261205 '+remote_root+'/tools/scale_freeze_transfer'])
    for local,remote_path in [(str(OUT)+'/',remote_root+'/results/scale-freeze-transfer-20261205/'),
                              (str(ROOT/'tools/scale_freeze_transfer')+'/',remote_root+'/tools/scale_freeze_transfer/')]:
        run(['rsync','-az','--timeout=20','--exclude','__pycache__','-e',transport,local,'bibaboba-vm:'+remote_path])
    report=ROOT/'results/baseline-suite-20261127'
    run(['rsync','-az','--timeout=20','-e',transport,*map(str,[report/'report.html',report/'topic-full.html',report/'summary.json']),'bibaboba-vm:'+remote_root+'/results/baseline-suite-20261127/'])
    run(['rsync','-az','--timeout=20','-e',transport,str(ROOT/'tools/baseline_suite/finish.py'),'bibaboba-vm:'+remote_root+'/tools/baseline_suite/'])
    expected={remote_root+'/results/baseline-suite-20261127/'+f:hashes[f] for f in ('report.html','topic-full.html')}
    expected[remote_root+'/results/scale-freeze-transfer-20261205/results.tar.gz']=hashes['results.tar.gz']
    code='import hashlib,json; from pathlib import Path; paths='+repr(list(expected))+';print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}))'
    check=subprocess.run(['ssh','-o','ConnectTimeout=12','bibaboba-vm','python3 -'],input=code,text=True,capture_output=True,check=True,timeout=30)
    assert json.loads(check.stdout)==expected
    final=dict(status='complete',completed_unix=time.time(),local_CPU_replays=28,report_card=card['url'],report_SHA256=hashes['report.html'],bibaboba_verified=True,GPU_used=False,Paperclip='excluded by user')
    (OUT/'FINAL.json').write_text(json.dumps(final,indent=2))
    run(['rsync','-az','--timeout=20','-e',transport,str(OUT/'FINAL.json'),'bibaboba-vm:'+remote_root+'/results/scale-freeze-transfer-20261205/'])
    registry=Path.home()/'.codex/exp-reports/registry.md';lines=registry.read_text().splitlines();hits=[i for i,line in enumerate(lines) if line.startswith('| vio-bench-online-baselines |')];assert len(hits)==1
    lines[hits[0]]=f'| vio-bench-online-baselines | {ROOT} | results/baseline-suite-20261127/report.html; bibaboba samepath; clearml://{task.id}; Paperclip excluded | 2026-12-05 | Scale freeze transfer:28localCPU replay,4datasets,SPCT3+heading,SE3scale1; mixed transfer,n1,draft. All curves/histograms archived. |'
    registry.write_text('\n'.join(lines)+'\n')
    print(json.dumps(final,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
