"""Sequential single-GPU baseline batch with wall/stall limits and failure capture."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--leap',type=Path,required=True)
    ap.add_argument('--weights',type=Path,required=True)
    args = ap.parse_args()
    root = args.root
    started = time.monotonic()
    jobs = [('m3ed','full'),('rosario','smoke'),('rosario','full')]
    results = []
    for ds,stage in jobs:
        if time.monotonic()-started > 7200:
            print('BATCH_LIMIT: remaining jobs not started',flush=True)
            break
        if ds=='rosario' and stage=='full' and results[-1]['rc'] != 0:
            print('Rosario full skipped because its technical smoke failed',flush=True)
            continue
        name = f'{ds}-{stage}'
        out = root/'out'/name
        out.mkdir(parents=True,exist_ok=True)
        log = root/'out'/f'{name}.log'
        cmd = [sys.executable,'-u',str(root/'code/methods/leapvo/run_upstream.py'),
               '--leap',str(args.leap),'--weights',str(args.weights),
               '--dataset',ds,'--out',str(out),'--max-wall-s','6000']
        if stage=='smoke':
            cmd += ['--max-frames','40']
        print('START',name,flush=True)
        with log.open('w') as stream:
            p = subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            (root/'batch_status.json').write_text(json.dumps(dict(stage='running',job=name,pid=p.pid,completed=results),indent=2))
            while p.poll() is None:
                remaining = 7200-(time.monotonic()-started)
                stall = time.time()-log.stat().st_mtime
                if remaining<=0 or stall>600:
                    print('WATCHDOG',name,'limit' if remaining<=0 else 'no output for 10 min',flush=True)
                    os.killpg(p.pid,signal.SIGTERM)
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGKILL)
                    break
                time.sleep(10)
            rc = p.wait()
        row = dict(job=name,rc=rc)
        taskid = out/'clearml_task_id.txt'
        if taskid.exists():
            row['clearml_task_id'] = taskid.read_text().strip()
            from clearml import Task
            task = Task.get_task(task_id=row['clearml_task_id'])
            task.upload_artifact('process.log',artifact_object=str(log))
            task.flush(wait_for_uploads=True)
            if rc:
                task.mark_failed(status_reason=f'baseline process exit {rc}',force=True)
        results.append(row)
        (root/'batch_status.json').write_text(json.dumps(dict(stage='between_jobs',completed=results),indent=2))
        print('FINISH',json.dumps(row),flush=True)
    (root/'batch_status.json').write_text(json.dumps(dict(stage='finished',completed=results),indent=2))
    print('BATCH_FINISHED',json.dumps(results),flush=True)


if __name__=='__main__':
    main()
