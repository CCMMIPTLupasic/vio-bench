from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
with ZipFile('TWIG-bias-state.zip','w',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for pattern in ['*.py','*.csv','*.log','README.md','*.pdf','preview.png','native/*.py','calibration/*.npz','data/*.npz','inputs/*.npz','features/*.npz','fits/*.npz','stats/*.npy','result/*-angles.npz','result/*-epi.npz','result/*-measurement.npz','result/*-est.npz']:
        for p in sorted(Path('.').glob(pattern)):
            if p.name!='amendments.py' and not p.name.endswith('-lidar.npz'):z.write(p)
with ZipFile('TWIG-bias-state.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'files OK')
