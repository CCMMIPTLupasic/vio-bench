from pathlib import Path
import subprocess,sys,os,zipfile,io,time
r=Path.home()/'vb/twig-calibration-20261216'
d=r/'m3ed-ponds'
d.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert set(z.namelist())=={'sand.py','ranges.py','stereo_rect.py'}
 z.extractall(d)
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
assert not (d/'ready').exists()
p=subprocess.Popen(['timeout','-k','5','8200',str(Path.home()/'mamba/envs/leap/bin/python'),'-u','sand.py'],cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=(d/'stage.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid)
