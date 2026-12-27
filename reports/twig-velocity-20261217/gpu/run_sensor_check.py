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
name='sensor_check'
if body:
 compile(body,name+'.py','exec')
 (cpu/(name+'.py')).write_bytes(body)
p=subprocess.run(['nice','-n','10',str(py),name+'.py',*'grass1 grass2 rough sand ponds m3ed winter summer rosario park garden'.split()],cwd=cpu,env=env)
raise SystemExit(p.returncode)
