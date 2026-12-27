from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for n in ('city','sand','ponds'):
 a=json.loads((r/'twig-calibration-20261216'/('m3ed-'+n)/(n+'-input.json')).read_text())['calibration']
 print(n,{k:a[k] for k in ('fx','fy','cx','cy','baseline_m')},a['fx']*a['baseline_m'])
print((d/'extra/extra.log').read_text()[-320:])
print((d/'cpu/accel_controls.log').read_text()[:750])
