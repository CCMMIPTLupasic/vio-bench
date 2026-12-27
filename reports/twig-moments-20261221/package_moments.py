from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
skip=set('amendments aggregate bounded check confirm controls epipolar pack physical preview report screen spread'.split())
with ZipFile('TWIG-moments.zip','w',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for pattern in ['*.py','*.csv','*.log','README.md','*.pdf','preview.png','native/*.py','data/*.npz','inputs/*.npz','features/*.npz','fits/*.npz','stats/*.npy','result/*-angles.npz','result/*-epi.npz','result/*-measurement.npz']:
        for p in sorted(Path('.').glob(pattern)):
            if (p.suffix!='.py' or p.stem not in skip) and not p.name.endswith('-lidar.npz'):z.write(p)
with ZipFile('TWIG-moments.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'files OK')
