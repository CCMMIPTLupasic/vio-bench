from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=d/'continuity';ext=root/'extra'
code=(ext/'extras.py').read_text()
assert (root/'more.log').read_text().endswith('finished\n')
for name in ['sand','city','ponds']:
 p=ext/name/'stage.log'
 assert 'ModuleNotFoundError' in p.read_text()
 p.rename(p.with_name('initial-stage.log'))
code=code.replace("r.parent/'native-lk-e0b9-20261129/deps'","r.parent.parent/'native-lk-e0b9-20261129/deps'").replace("check=r.parent/'twig-calibration-20261216'", "check=r.parent.parent/'twig-calibration-20261216'").replace("['grass2','grass1','rough','city','sand','ponds']","['city','sand','ponds']")
assert (r/'native-lk-e0b9-20261129/deps').is_dir()
(ext/'retry.py').write_text(code)
proc=subprocess.Popen(['timeout','-k','5',str(int(1797546780-time.time())),str(py),'retry.py'],cwd=ext,env=env,stdin=subprocess.DEVNULL,stdout=(root/'retry.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(proc.pid)
f=root/'geometry-right'
print(len(list(Path((f/'ramdir').read_text()).glob('*/*/*.png'))))
print((f/'right.log').read_text()[-114:])
