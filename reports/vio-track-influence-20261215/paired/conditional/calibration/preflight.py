from pathlib import Path
import subprocess,os,time,shutil
r=Path.home()/'vb/twig-calibration-20261216'
print(time.time(),r.exists(),shutil.disk_usage(r.parent))
os.environ['LD_LIBRARY_PATH']=str(r.parent/'track-geometry-20261211-090236/driver-libs')
subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv'])
subprocess.run("find /srv/mlteam/workspace/datasets -iname '*depth_gt*' -o -iname '*tree_tunnel*'|head -20",shell=True)
