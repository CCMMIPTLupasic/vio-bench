"""Run from archive root, after installing the requirements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
base=Path(__file__).parent.resolve()
root=base.parents[2]
os.chdir(root)
sys.path.insert(0,str(root))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from tools.track_influence.study import evaluate_revisions
from tools.track_influence.trajectories import audit
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    run('-m','pytest','tools/track_influence','-q')
    run('-m','tools.track_influence.paired',root/'reports',base)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(base/'m3ed.zip') as cache:cache.extractall(tmp)
        res=evaluate_revisions(root/'reports/vio-gpu-session-20261211',Path(tmp)/'m3ed',base)
        (base/'ranking.json').write_text(json.dumps(res,indent=2))
    run('-m','tools.track_influence.compare_scores',base)
    run(base/'summary_cpu.py')
    jobs=base/'measurements.zip'
    audit(jobs,root/'reports/vio-window-study-20261212',base)
    run(base/'winter.py',jobs)
    run(base/'report.py')
