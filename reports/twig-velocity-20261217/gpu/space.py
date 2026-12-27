from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
print(root.exists(),[(x.name,x.stat().st_size//2**20) for x in (root/'raw_ros1').glob('*.bag') if x.name in ('Z-Rough-Road01.bag','Grass01.bag','Grass02.bag')])
print((d/'geometry-right/right.log').read_text()[-250:])
print((d/'live/runner.log').read_text()[-480:])
print('cal',[(s.name,(s/'ready').read_text()[:20]) for s in (r/'twig-calibration-20261216').glob('m3ed*') if (s/'ready').exists()])
print('free',shutil.disk_usage(r).free//2**20)
subprocess.run([str(py),'-c','import rosbags,h5py,cv2;print(cv2.__version__)'],env=env)
