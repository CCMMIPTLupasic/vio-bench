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
name='link_coherent'
compile(body,name+'.py','exec')
with (cpu/(name+'.py')).open('xb') as f:f.write(body)
assert not (cpu/'stop').exists()
proc=subprocess.Popen(['nice','-n','14','timeout','-k','5',str(int(1797546200-time.time())),str(py),name+'.py'],cwd=cpu,env=env,stdin=subprocess.DEVNULL,stdout=(cpu/(name+'.log')).open('x'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(3)
print(proc.pid,proc.poll(),len(list((cpu/'linkwhole').glob('*.csv'))),(cpu/(name+'.log')).read_text()[-320:])
