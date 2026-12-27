from pathlib import Path
import shutil
r=Path.home()/'vb/twig-calibration-20261216'
for p in sorted(r.glob('m3ed*')):
 print(p.name,(p/'stage.log').read_text()[-280:])
for p in sorted(r.glob('lidar*.log')):
 print(p.name,[line[:210] for line in p.read_text().splitlines() if 'clearml' not in line.lower()][-4:])
