from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for b in d.glob('live*'):
 print(b.name,[(f.parent.name,z['status'],round(z.get('APE',0),5),round(z.get('fps',0),2)) for f in sorted(b.glob('*/state.json')) if (z:=json.loads(f.read_text()))])
 for q in sorted(b.glob('*/state.json')):
    a=json.loads(q.read_text())
    if a['status']!='done':
        print(q.parent.name,a['status'])
        if (q.parent/'log').exists():print((q.parent/'log').read_text()[-600:])
 print((b/'runner.log').read_text()[-260:])
print('right',(d/'geometry-right/right.log').read_text()[-250:])
print('time',time.time(),'space',shutil.disk_usage(r).free//2**20,shutil.disk_usage('/dev/shm').free//2**20)
for f in (d/'cpu').glob('*.log'):print(f.name,f.read_text()[-380:])

