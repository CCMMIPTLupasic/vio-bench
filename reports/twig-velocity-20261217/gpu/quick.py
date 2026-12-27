from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
print('time',time.time(),shutil.disk_usage(r).free//2**20)
f=d/'extra/cityfix.log'
print(f.read_text()[-280:]);p=d/'extra/cityfix'
print((p/'stage.log').read_text()[-110:])
if (p/'runner.log').exists():print((p/'runner.log').read_text()[-250:])
for f in p.glob('*/state.json'):
 x=json.loads(f.read_text())
 print(f.parent.name,x['status'],x.get('APE',''))
 if x['status']=='failed':print((f.parent/'log').read_text()[-460:])
for n in ('coherent','observer','observer-start','shift'):
    print(n,len(list((d/'cpu'/n).glob('*.csv'))))
for f in (d/'cpu').glob('*.log'):print(f.name,f.read_text()[-60:])
