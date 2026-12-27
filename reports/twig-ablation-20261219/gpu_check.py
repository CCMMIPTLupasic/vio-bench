from pathlib import Path
import subprocess
root=Path.home()/'vb'
print('Project', (root/'twig-velocity-20261217').is_dir())
subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv'])
