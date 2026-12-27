from pathlib import Path
import time,subprocess,os
r=Path.home()/'vb/twig-ablation-20261215'
os.environ["LD_LIBRARY_PATH"]=str(r.parent/"track-geometry-20261211-090236/driver-libs")
print('remain',float((r/'deadline').read_text())-time.time())
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv'],text=True))
print(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True))
