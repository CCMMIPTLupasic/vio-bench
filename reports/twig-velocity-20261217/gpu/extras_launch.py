from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
left=int(float((d/'deadline').read_text())-time.time())-70
assert left>1200
p=d/'extra'
p.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(f).is_absolute() and '..' not in Path(f).parts and f.endswith(('.py','.json','.zip')) for f in z.namelist())
 z.extractall(p)
for x in p.rglob('*.py'):compile(x.read_bytes(),str(x),'exec')
child=subprocess.Popen(['timeout','-k','5',str(left),str(py),'extras.py'],env=env,cwd=p,stdin=subprocess.DEVNULL,stdout=(p/'extra.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(child.pid)
print((d/'geometry-right/right.log').read_text()[-240:])
print([(f.parent.name,json.loads(f.read_text())['status']) for f in d.glob('live/*/state.json')])
print((d/'live/runner.log').read_text()[-300:])
