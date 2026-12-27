from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')

c=d/'cpu';a=d/'continuity';e=a/'extra'
print('time',time.time(),'space',shutil.disk_usage(r).free//2**20,'CPU',[(k,len(list((c/k).glob('*.csv')))) for k in ['coherent','pairlink','linkwhole']])
print('checkdv',len(list(c.glob('checkdv-*.csv'))))
for k in ['link_coherent','link_tail','tilt_recheck']:
 f=c/(k+'.log')
 if f.is_file():print(k,f.read_text().splitlines()[-1:] if k=='link_coherent' else f.read_text()[-85:])
for ds in ['ponds']:
 log=e/ds/'stage.log'
 if log.is_file():print(ds,log.read_text().splitlines()[-3:])
print('gpu',[(x['ds'],x['status'],round(x.get('APE',0.),4)) for x in [json.loads(p.read_text()) for p in list((a/'live').glob('*/state.json'))+list(e.glob('*/*/state.json'))]])
for path in [a/'retry.log']:
 print(path.name,path.read_text()[-132:])
print('mem',subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,env=env,text=True).stdout)
