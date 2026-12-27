import os;os.environ['LD_LIBRARY_PATH']=os.path.expanduser('~/vb/track-geometry-20261211-090236/driver-libs')
from pathlib import Path
import time,subprocess,shutil
r=Path.home()/'vb/twig-ablation-20261215'
print('s remaining',int(float((r/'deadline').read_text())-time.time()),shutil.disk_usage(r).free)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv'],text=True))
print(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True))
