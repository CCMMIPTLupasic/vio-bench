from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
cpu=d/'cpu'
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
gate="""import subprocess,time,sys,os
from pathlib import Path
root=Path.cwd()
while time.time()<1797518100:
    if (root/'stop').exists():raise SystemExit
    if all((Path('..')/x/'runner.log').read_text().endswith('finished\\n') for x in ('live','live-pace')):break
    time.sleep(20)
for tag in sys.argv[1:]:
    if time.time()>1797546200 or (root/'stop').exists():break
    subprocess.run([sys.executable,'remote_cases.py',tag],check=True)
"""
(cpu/'dispatch.py').write_text(gate)
for tags in [['observer','observer-start'],['coherent']]:
 p=subprocess.Popen(['nice','-n','12','timeout','-k','5',str(int(1797546500-time.time())),str(py),'dispatch.py',*tags],env=env,cwd=cpu,stdin=subprocess.DEVNULL,stdout=(cpu/(tags[0]+'.log')).open('x'),stderr=subprocess.STDOUT,start_new_session=True)
 print(p.pid,tags)
print((d/'geometry-right/right.log').read_text()[-210:])
print('staged',len(list(Path((d/'geometry-right/ramdir').read_text()).glob('*/data/*.png'))))
print([(x.name,x.is_dir()) for x in r.glob('twig-calibration-20261216/*') if 'grass' in x.name or 'rough' in x.name or 'm3dgr' in x.name])
print([(z.name, (z/'images').exists()) for z in r.glob('twig-*/m3ed*') if z.is_dir()])
