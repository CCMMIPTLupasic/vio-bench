from pathlib import Path
import shutil
r=Path.home()/'vb/twig-ablation-20261215/power-right'
print((r/'right.log').read_text()[-1250:])
print((r/'prefetch.log').read_text()[-800:])
print(shutil.disk_usage('/dev/shm'))
