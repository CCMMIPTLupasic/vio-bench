from pathlib import Path
import shutil
r=Path.home()/'vb/twig-calibration-20261216'
def size(f):return sum(i.stat().st_size for i in f.rglob('*') if i.is_file() and not i.is_symlink())//2**20
for p in (r,Path('/dev/shm')):print(p.name,shutil.disk_usage(p).free//2**20)
for p in list(r.glob('m3ed-*'))+list(r.glob('*/registered-*')):
 print(p.name,size(p),len(list(p.rglob('*.npz'))),len(list(p.rglob('*.png'))))
