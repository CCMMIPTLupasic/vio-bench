from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=d/'continuity'
print(time.time())
p=root/'geometry-right';here=Path((p/'ramdir').read_text())
for ds in ['winter','summer']:
 t=sorted(q.stat().st_mtime for q in (here/ds/'data').glob('*.png'))
 if t:print(ds,len(t),round(time.time()-t[-1]),[sum(v>time.time()-k for v in t) for k in (60,300,600)])
for f in root.glob('extra/*/stage.log'):
 print(f.parent.name,f.read_text()[-370:])
print((root/'retry.log').read_text()[-300:])
print('CPU tasks',[(f,len(list((d/'cpu'/f).glob('*.csv')))) for f in ('coherent','pairlink')])

