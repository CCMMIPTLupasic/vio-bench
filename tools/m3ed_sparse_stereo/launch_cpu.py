"""Run preregistered CPU probe once; collect on completion, no status polling."""
import json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205';H='/dev/shm/vio-sparse-stereo-andrey-20261205/experiment'
SSH=['ssh','-o','ConnectTimeout=12','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=6','-o','IPQoS=none','gpu']
cmd=f'mkdir -p {H}/clearml-cache; env CUDA_VISIBLE_DEVICES= CLEARML_CACHE_DIR={H}/clearml-cache PYTHONPATH={H} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 600 /home/andreyostanin/mamba/envs/leap/bin/python -u {H}/cpu_probe.py'
with (D/'cpu-probe.log').open('w') as log:p=subprocess.run(SSH+[cmd],stdout=log,stderr=subprocess.STDOUT,timeout=660)
subprocess.run(['rsync','--timeout=30','-az','-e','ssh -o ConnectTimeout=12 -o IPQoS=none',f'gpu:{H}/cpu-probe/',str(D/'cpu-probe')+'/'],check=True,timeout=90)
assert p.returncode==0,(D/'cpu-probe.log').read_text()[-2500:]
x=json.loads((D/'cpu-probe/result.json').read_text());print(json.dumps(dict(status=x['status'],task_id=x['task_id'],CPU_s=x['CPU_total_s'],paired=x['paired_GT'],birth=x['paired_birth_GT']),ensure_ascii=False),flush=True)
