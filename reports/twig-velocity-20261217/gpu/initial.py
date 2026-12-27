from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for b in d.glob('live*'):
 print(b,(b/'runner.log').read_text()[-1050:])
 for q in sorted(b.glob('*/state.json')):
    a=json.loads(q.read_text())
    if a['status']!='done':
        print(q.parent.name,a['status'])
        if (q.parent/'log').exists():print((q.parent/'log').read_text()[-1100:])
print('time',time.time(),'space',shutil.disk_usage(r).free//2**20,shutil.disk_usage('/dev/shm').free//2**20)
for f in (d/'geometry-right').glob('*.ready'): print(f,repr(f.read_text()[:200]))
print([x.name for x in (d/'geometry-right').iterdir()][:30])
print([(str(f),f.read_text()[:140],Path(f.read_text().strip()).exists()) for f in r.glob('*/geometry-right/*.ready')][:20])
print([x.name for x in r.iterdir() if 'fomo' in x.name.lower()])
print([x.name for x in Path('/dev/shm').glob('*twig*')][:20])
