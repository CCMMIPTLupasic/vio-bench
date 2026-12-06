"""CPU analysis of completed diagnostic captures, with its own ClearML job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--prep',type=Path,required=True)
    ap.add_argument('--dataset',choices=['rosario','m3ed'],required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--wait-seconds',type=int,default=0,help='wait for the already running capture, without GPU work')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/ba_counterfactual_cpu_20261105',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','ba-diagnostic','HIG-115'])
    src=Path(__file__).parent/'analyze_ba_snapshots.py'
    cmd=[sys.executable,'-u',str(src),'--run',str(a.run),'--prep',str(a.prep),'--dataset',a.dataset,'--out',str(a.out)]
    provenance=dict(command=cmd,gpu_inference=False,source_gpu_task=(a.run/'clearml_task_id.txt').read_text().strip(),
                    cpu_only=True,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                    replay_sha256=hashlib.sha256((src.parent/'ba_audit.py').read_bytes()).hexdigest())
    task.connect(provenance);(a.out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    (a.out/'clearml_task_id.txt').write_text(task.id)
    error=None
    try:
        if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
        deadline=time.monotonic()+a.wait_seconds
        while not (a.run/'run_stats.json').exists():
            if (a.run/'error.txt').exists():raise RuntimeError('Source capture failed; preserved snapshots remain available')
            if time.monotonic()>=deadline:raise TimeoutError('Source capture did not finish within CPU watcher deadline')
            time.sleep(5)
        with (a.out/'process.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1500)
        result=json.loads((a.out/'counterfactuals.json').read_text())
        task.get_logger().report_single_value('windows',result['windows'])
        task.get_logger().report_single_value('control_ape_se3_m',result['control_full_ape_se3_m'])
        for group,data in result['summary'].items():
            for key,value in data.items():task.get_logger().report_single_value(group+'/'+key,value)
    except BaseException as e:
        error=e;(a.out/'error.txt').write_text(traceback.format_exc())
    finally:
        for f in sorted(a.out.glob('*')):
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        for f in (src,src.parent/'ba_audit.py',src.parent/'audit_point_regions.py'):
            task.upload_artifact('source__'+f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True)
        fresh=Task.get_task(task_id=task.id)
        if error is None and 'counterfactuals.json' not in fresh.artifacts:error=RuntimeError('Artifact upload unverified')
        tid=task.id;task.close()
        if error:Task.get_task(task_id=tid).mark_failed(status_reason=str(error)[:200],force=True)
    if error:raise error
    print('CPU_ANALYSIS_DONE',a.dataset,tid,flush=True)


if __name__=='__main__':main()
