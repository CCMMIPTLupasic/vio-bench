from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
print('time',time.time(),shutil.disk_usage(r).free//2**20,shutil.disk_usage('/dev/shm').free//2**20)
cx=d/'continuity'
for path in [cx/'live/runner.log',*(cx/'extra').glob('*/runner.log')]:
 if not path.exists():continue
 for f in path.parent.glob('*/state.json'):
    x=json.loads(f.read_text());print(x['ds'],x['status'],round(x.get('APE',0),5),round(x.get('fps',0),3))
    if x['status']=='failed' and (f.parent/'log').exists():print((f.parent/'log').read_text()[-530:])
 print(path.parent.name,path.read_text()[-132:])
for f in [cx/'geometry-right/right.log',cx/'extras.log',cx/'reschedule.log',cx/'more.log',cx/'retry.log',*(cx/'extra').glob('*/stage.log')]:
 if f.exists():print(f.name,f.read_text()[-170:])
for n in ('coherent','observer','observer-start','shift','pairlink'):print(n,len(list((d/'cpu'/n).glob('*.csv'))))
for f in (d/'cpu').glob('*.log'):print(f.name,f.read_text()[-100:])

print('current',len(list(Path((cx/'geometry-right/ramdir').read_text()).glob('*/*/*.png'))))
