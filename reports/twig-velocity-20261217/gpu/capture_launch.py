from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile,tempfile
e=d/'extra'
jobs=e/'extra.log'
print(jobs.read_text()[-250:])
folder=d/'capture'
folder.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(f).is_absolute() and '..' not in Path(f).parts and f.endswith(('.py','.json')) for f in z.namelist())
 z.extractall(folder)
for ds in ['city','sand','ponds']:
 orig=e/ds
 if (orig/'stage.log').exists() or (orig/'runner.log').exists():print('already started',ds);continue
 for name in ['capture_hook.py','hook.py','runner.py','jobs.json']:
    a=orig/name;b=folder/ds/name
    if a.exists():
        if name=='jobs.json':assert json.loads(a.read_text())==json.loads(b.read_text())[:3]
        else:assert 'single' in a.read_text()
        shutil.copyfile(a,folder/ds/(name+'.original'))
    temp=orig/(name+'.stage')
    temp.write_bytes(b.read_bytes());temp.replace(a)
 print('ready for separate capture',ds)
program="""import time,os,subprocess,sys,shutil,tempfile
from pathlib import Path
root=Path.cwd()
while time.time()<1797542000:
    if (root/'stop').exists():raise SystemExit
    if (root.parent/'extra/extra.log').read_text().endswith('finished\\n'):break
    time.sleep(20)
for ds in ['grass1','grass2','rough']:
    if (root/'stop').exists() or time.time()>1797543700:break
    batch=root/ds
    if shutil.disk_usage(root).free<2050*2**20:break
    with tempfile.TemporaryDirectory(dir=root) as work:
        with (batch/'runner.log').open('x') as out:
            subprocess.run(['timeout','-k','5','2400',sys.executable,'runner.py'],cwd=batch,env=dict(os.environ,TEMP_SCENE=work),stdout=out,stderr=subprocess.STDOUT)
        state=batch/(ds+'-singleobserver-capture')/'state.json'
        print(ds,state.read_text()[-300:] if state.exists() else 'failed',flush=True)
print('finished',flush=True)
"""
(folder/'batch.py').write_text(program)
p=subprocess.Popen(['timeout','-k','5',str(int(1797546700-time.time())),str(py),'batch.py'],env=env,cwd=folder,stdin=subprocess.DEVNULL,stdout=(folder/'batch.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid)
