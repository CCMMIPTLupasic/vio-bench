from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for f in d.glob('extra/sand/*capture'):
 print([p.name for p in f.iterdir()])
 print((f/'log').read_text()[-920:])
 print((f/'state.json').read_text()[:250])
print((d/'extra/sand/runner.log').read_text()[-580:])
print((d/'extra/extra.log').read_text()[-370:])
print([x for x in (d/'extra/sand/runner.py').read_text().splitlines() if 'capture' in x])
