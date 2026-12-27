from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

import zipfile
cmd=json.loads((r/'talk-live-v3/m3ed/command.json').read_text())
asl=Path(cmd[cmd.index('--asl')+1]);cam=asl/'mav0/cam0'
files=[line.strip().split(',') for line in (cam/'data.csv').read_text().splitlines() if not line.startswith('#') and line.strip()]
with zipfile.ZipFile(sys.stdout.buffer,'w') as zip:
 for stamp in [34.08,34.20,34.32]:
    t,k=min(files,key=lambda x:abs(float(x[0])*1.e-9-stamp))
    assert abs(float(t)*1.e-9-stamp)<1.e-6,(t,k,files[0])
    assert Path(k).name==k
    zip.write(cam/'data'/k, str(t)+Path(k).suffix)

