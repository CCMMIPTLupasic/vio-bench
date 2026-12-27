from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

cpu=d/'cpu'
print((cpu/'tilt_check.log').read_text()[-430:])
print('tiltchecks',len(list(cpu.glob('tiltcheck-*.csv'))))
print((cpu/'link_coherent.log').read_text()[-185:])
print('linkwhole',len(list((cpu/'linkwhole').glob('*.csv'))))
print((d/'continuity/retry.log').read_text()[-420:])
print((d/'continuity/geometry-right/right.log').read_text()[-96:])
print('gpu',subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,env=env,text=True).stdout)
