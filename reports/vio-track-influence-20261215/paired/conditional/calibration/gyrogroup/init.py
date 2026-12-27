from pathlib import Path
import time,os,json,shutil,subprocess
r=Path.home()/'vb/twig-gyrogroup-20261216'
end=1797445800
assert time.time()<end
r.mkdir()
(r/'deadline').write_text(str(end))
print('seconds left',end-time.time(),'free GiB',shutil.disk_usage(r).free/2**30,shutil.disk_usage('/dev/shm').free/2**30)
os.environ['LD_LIBRARY_PATH']=os.path.expanduser('~/vb/track-geometry-20261211-090236/driver-libs')
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv'],text=True))
print('shared datasets',[x.name for x in Path('/srv/mlteam/workspace').iterdir() if any(k in x.name.lower() for k in ['m3ed','vio','rover','fomo','rosario','scout'])])
