from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

import zipfile
base=d/'continuity'
with zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 z.write(d/'matched/link-verified.csv','link-verified.csv')
 for x in [base/'live',*(base/'extra').glob('*')]:
    if not (x/'runner.log').exists():continue
    for f in x.glob('*/state.json'):
        state=json.loads(f.read_text())
        if state['status']!='done':continue
        for field in ('state.json','result.json','arrival.npy','live.txt','anchor.txt'):
            q=f.parent/field
            if q.is_file():z.write(q,q.relative_to(base))
        ds=state['ds']
        if x.parent==base/'extra':
            for field in (ds+'.npz',ds+'-input.json'):
                q=x/field
                if q.is_file():z.write(q,q.relative_to(base))
