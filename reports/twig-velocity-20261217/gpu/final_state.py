from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

c=d/'cpu';a=d/'continuity'
for k in ('paired_link','link_coherent','link_tail','tilt_recheck','observer','coherent'):
 p=c/(k+'.log')
 print(k,p.read_text().splitlines()[-1][-64:])
print('gpu work finished',(a/'retry.log').read_text().endswith('finished\n'),(a/'geometry-right/release').exists())
print('continuity output count',sum(json.loads(f.read_text())['status']=='done' for f in list((a/'live').glob('*/state.json'))+list((a/'extra').glob('*/*/state.json'))))
print('GPU memory and use',subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,env=env,text=True).stdout)
