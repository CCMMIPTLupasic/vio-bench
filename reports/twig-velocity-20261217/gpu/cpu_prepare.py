from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
cpu=d/'cpu'
cpu.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(f).is_absolute() and '..' not in Path(f).parts and f.endswith(('.py','.json','.npz','.cpp','.freeze')) for f in z.namelist())
 z.extractall(cpu)
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
for name in ['error_state','kinematic']:
 subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',name+'.cpp','-o',name+'.dylib'],cwd=cpu,check=True)
for f in ['gate.freeze','confirm.freeze']:
 subprocess.run(['sha256sum','-c',f],cwd=cpu,check=True)
subprocess.run([str(py),'-c','from remote_cases import *; print([(r["model"],r["ape"]) for r in experiments(original("m3ed","main")[1])])'],cwd=cpu,env=env,check=True)
print('ready',list(cpu.glob('*.dylib')))
