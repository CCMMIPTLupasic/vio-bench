from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
cpu=d/'cpu'
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
body=sys.stdin.buffer.read()
if body:
 compile(body,'contrast.py','exec')
 (cpu/'contrast.py').write_bytes(body)
names=['m3ed','winter','summer','rosario','park','garden']
for k in ('extra','capture'):
    names.extend(f.parent.parent.name for f in (d/k).glob('*/**/window-input.npz') if json.loads((f.parent/'state.json').read_text())['status']=='done')
for n in names:
   if not (cpu/('contrast-'+n+'.csv')).exists():
      p=subprocess.run(['nice','-n','10',str(py),'contrast.py',n],cwd=cpu,env=env,capture_output=True,text=True)
      print(n,p.returncode,p.stdout[-410:],p.stderr[-310:])

