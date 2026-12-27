from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import os
for mode in ('code','replay'):
    name='TWIG-drift-'+mode+'.zip'
    patterns=['*.py','*.csv','*.json','*.pdf','README.md','signals/*','trace/*.csv','example/*','corrected/*.csv','shift/*.csv']
    if mode=='replay':patterns+=['pairs/*.npz','shift/*.npz','inputs/*','trace/*.npz']
    with ZipFile(name,'w')as z:
        for pat in patterns:
            for f in sorted(Path('.').glob(pat)):
                if f.name in ['no_memory.py','no_memory.csv']or f.name.endswith('-no_memory.csv'):continue
                z.write(f,f,compress_type=ZIP_STORED if f.suffix=='.npz' else ZIP_DEFLATED)
        if mode=='replay':
            for f in Path('../twig-prob-20261221/extra').glob('spot_*.npz'):
                z.write(f,'upstream/extra/'+f.name,compress_type=ZIP_STORED)
            with ZipFile('../twig-prob-20261221/TWIG-probability.zip')as v:
                for s in v.namelist():
                    if s.endswith(('.py','.json','.csv','.npz','.npy','.md')):
                        z.writestr('upstream/'+s,v.read(s),compress_type=ZIP_STORED if s.endswith('.npz') else ZIP_DEFLATED)
    with ZipFile(name)as z:
        assert z.testzip() is None
        print(name,len(z.namelist()),Path(name).stat().st_size)
