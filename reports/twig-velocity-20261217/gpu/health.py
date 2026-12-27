from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
print(Path('/proc/driver/nvidia/version').read_text())
subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.used,memory.free,utilization.gpu','--format=csv'],env=env)
subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv'],env=env)
subprocess.run(['df','-h',str(r),'/tmp','/dev/shm'])
print('existing jobs', (src/'jobs.json').read_text()[:1450]);print((src/'runner.py').read_text()[:2200])
print('caches',[(x.name, [m.name for m in x.iterdir()][:12]) for x in [src/'m3ed-singleHorizon',r/'twig-gyrogroup-20261216/n4']])
subprocess.run([str(py),'-c','import cv2,numpy,scipy,torch; print(cv2.__version__,numpy.__version__,scipy.__version__,torch.__version__,torch.cuda.is_available())'],env=env)
