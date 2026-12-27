from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
print('time',time.time(),'space',shutil.disk_usage(r).free//2**20,shutil.disk_usage('/dev/shm').free//2**20)
for b in [*d.glob('live*'),*sorted((d/'extra').glob('*'))]:
 path=b/'runner.log'
 if not path.exists():continue
 jobs=[(f.parent.name,z['status'],round(z.get('APE',0),5),round(z.get('fps',0),2)) for f in sorted(b.glob('*/state.json')) if (z:=json.loads(f.read_text()))]
 print(b.name,jobs)
 s=path.read_text()
 if s.endswith('finished\n') and not any(k[1]=='failed' for k in jobs):continue
 print(s[-340:])
 for name,st,*_ in jobs:
    if st!='done' and (b/name/'log').exists():print((b/name/'log').read_text()[-(800 if st=='failed' else 150):])
print('right',(d/'geometry-right/right.log').read_text()[-160:])
for f in [*(d/'cpu').glob('*.log'),d/'extra/extra.log',*(d/'extra').glob('*/stage.log')]:
 if f.exists():print(f.name,f.read_text()[-330:])
for name in ['coherent','observer','observer-start']:
 print(name,len(list((d/'cpu'/name).glob('*.csv'))))

