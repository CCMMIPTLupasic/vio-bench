from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

import zipfile
with zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_STORED) as z:
 for batch in ('extra','capture'):
    for path in (d/batch).glob('*/*/window-input.npz'):
        scene=path.parent.parent
        name=path.parent.name.split('-')[0]
        if not (path.parent/'live.txt').exists():continue
        for p in (path,path.parent/'live.txt',scene/(name+'.npz')):
            z.write(p,str(p.relative_to(d)).replace('extra/cityfix/','extra/city/'))
