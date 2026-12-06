"""Collect optional results and trigger the same topic/KG/delivery callback."""
import json
import subprocess
import sys
from listen import collect, D, R, SSH

child = subprocess.Popen(SSH + ['tail -n +1 --follow=name --retry ~/vb/depth-research-2h-20261205/optional-events.jsonl'],
                         stdout=subprocess.PIPE, text=True)
try:
    for line in child.stdout:
        e = json.loads(line)
        if e['type'] == 'job_finished':
            receipt = collect(e)
            with (D / 'optional-collection-ledger.jsonl').open('a') as f:
                f.write(json.dumps(receipt) + '\n')
            print('OPTIONAL_COLLECTED', e['mode'], flush=True)
        elif e['type'] == 'optional_finished':
            (D / 'optional-complete.json').write_text(json.dumps(e, indent=2))
            subprocess.run([sys.executable, '-u', str(R / 'tools/depth_research_2h/update.py')], cwd=R, check=True, timeout=420)
            print('OPTIONAL_FINISHED', e, flush=True)
            break
finally:
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
