from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=d/'continuity'
live=root/'live'
assert not any(f.exists() for f in [root/'geometry-right/release',root/'stop',live/'stop'])
assert not (root/'geometry-right/summer.ready').exists()
assert not (root/'extras.log').stat().st_size
assert all(json.loads(f.read_text())['status']=='done' for f in live.glob('*/state.json'))
(root/'stop').touch()
print('marked wrapper to return at next idle check')
program="""from pathlib import Path
import sys,time,os,subprocess
root=Path.cwd()
live=root/'live'
right=root/'geometry-right'
left=lambda:float((root/'deadline').read_text())-time.time()
time.sleep(50)
assert not (right/'release').exists()
(live/'stop').touch()
while not (live/'runner.log').read_text().endswith('finished\\n'):
    if left()<500:raise SystemExit
    time.sleep(10)
print('extra starting',time.time(),flush=True)
extra=subprocess.Popen([sys.executable,'extras.py'],cwd=root/'extra',stdin=subprocess.DEVNULL,stdout=(root/'more.log').open('x'),stderr=subprocess.STDOUT)
for ds in ['winter','summer']:
    if (live/(ds+'-singlecontinuity')/'result.json').is_file():continue
    while not (right/(ds+'.ready')).exists():
        if left()<480 or (root/'abort').exists():break
        time.sleep(20)
    if not (right/(ds+'.ready')).exists():break
    print('stereo ready',ds,time.time(),flush=True)
    subprocess.run([sys.executable,'resume.py',ds],cwd=live,check=True)
(right/'release').touch()
print('released',time.time(),flush=True)
print('extra done',extra.wait(),time.time(),flush=True)
"""
s=(live/'runner.py').read_text()
s=s.replace("jobs=load(dst/'jobs.json')","jobs=[[sys.argv[1],'singlecontinuity']]").replace("dst/'stop'","dst/'abort'")
(live/'resume.py').write_text(s)
compile(program,'reschedule','exec')
(root/'reschedule.py').write_text(program)
p=subprocess.Popen(['timeout','-k','5',str(int(1797547225-time.time())),str(py),'reschedule.py'],env=env,cwd=root,stdin=subprocess.DEVNULL,stdout=(root/'reschedule.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid,(root/'geometry-right/right.log').read_text()[-125:])
