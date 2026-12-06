"""Deterministic process-completion hook; no model/status polling."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
grant = json.loads((H / 'grant.json').read_text())
deadline = grant['deadline_unix'] - grant['GPU_reserve_s']
env = dict(os.environ)
env.update(json.loads((H / 'driver-env.json').read_text())['environment'])
env['VIO_JOB_MANAGES_LOCK'] = '1'
assert not (H / 'OPTIONAL_STARTED.json').exists()
(H / 'OPTIONAL_STARTED.json').write_text(json.dumps(dict(start_unix=time.time(),wait_for='COMPLETE.json')))
events = H / 'optional-events.jsonl'
events.touch(exist_ok=False)


def event(row):
    with events.open('a') as f:
        f.write(json.dumps(dict(time_unix=time.time(), **row)) + '\n')


reason = 'not enough budget after priority jobs'
try:
    while not (H / 'COMPLETE.json').exists() and time.time() < deadline - 480:
        time.sleep(2)
    primary = H / 'PRIMARY_COMPLETE.json'
    if ((H / 'COMPLETE.json').exists() and primary.exists()
            and json.loads(primary.read_text())['successes'] == 6 and deadline - time.time() >= 480):
        for mode, reserve in (('smoke', 360), ('full', 240)):
            if deadline - time.time() < reserve:
                reason = 'not enough budget before ' + mode
                break
            out = H / 'jobs/m3ed/far_init' / mode
            assert not out.exists()
            with (H / f'm3ed-far_init-{mode}.log').open('w') as log:
                child = subprocess.Popen([sys.executable, '-u', str(H / 'job.py'), 'm3ed', 'far_init', mode],
                                         env=env, cwd=H, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = child.wait(timeout=max(1, grant['deadline_unix'] - time.time() - 120))
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    rc = 124
            result = out / 'result.json'
            row = dict(type='job_finished',case='m3ed',policy='far_init',mode=mode,exit_code=rc,result_exists=result.exists())
            if result.exists():
                row['result_sha256'] = hashlib.sha256(result.read_bytes()).hexdigest()
            event(row)
            if rc or not result.exists():
                reason = 'failed ' + mode
                break
        else:
            reason = 'done'
finally:
    row = dict(type='optional_finished', status=reason)
    (H / 'OPTIONAL_COMPLETE.json').write_text(json.dumps(row))
    event(row)
