from pathlib import Path
import subprocess,time,shutil
r=Path.home()/'vb'
print(time.time(),shutil.disk_usage(r).free//2**30)
print([d.name for d in r.iterdir() if 'twig' in d.name])
for d in [r/'twig-gyrogroup-20261216',r/'twig-gyrogroup-20261216/n5']:
 if d.exists():print(d,[x.name for x in d.iterdir()][:40])
for p in (r/'AGENTS.md',Path.home()/'AGENTS.md'):
 if p.exists():print(p,p.read_text()[:2500])
subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.used,memory.free,utilization.gpu','--format=csv'])
subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv'])
print('leap', (Path.home()/'mamba/envs/leap/bin/python').exists())
