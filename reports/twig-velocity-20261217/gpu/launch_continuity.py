from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
assert (d/'extra/cityfix.log').read_text().find("['done', 'done', 'done', 'done']")>=0
base=d/'continuity'
left=int(float((d/'deadline').read_text())-time.time())-240
assert left>7500 and shutil.disk_usage(d).free>2140*2**20
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,env=env).strip()
base.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(f).is_absolute() and '..' not in Path(f).parts and f.endswith(('.py','.json','.zip')) for f in z.namelist())
 z.extractall(base)
(base/'deadline').write_text((d/'deadline').read_text())
for f in src.glob('*.npz'):(base/'live'/f.name).symlink_to(f)
def start(where,name,log,params):
 p=subprocess.Popen(['timeout','-k','5',str(left),str(py),name],env=params,cwd=base/where,stdin=subprocess.DEVNULL,stdout=(base/where/log).open('x'),stderr=subprocess.STDOUT,start_new_session=True)
 print(name,p.pid)
start('geometry-right','right.py','right.log',dict(env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'))
start('live','runner.py','runner.log',env)
script="""from pathlib import Path
import time,os,sys,subprocess
r=Path.cwd()
while time.time()<float((r/'deadline').read_text())-300:
    if (r/'stop').exists():raise SystemExit
    if (r/'live/runner.log').read_text().endswith('finished\\n'):break
    time.sleep(20)
(r/'geometry-right/release').touch()
subprocess.run([sys.executable,'extras.py'],cwd=r/'extra',check=True)
"""
(base/'queue.py').write_text(script)
start('.','queue.py','extras.log',env)
