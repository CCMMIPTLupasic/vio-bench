from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
deadline=1797547525
left=int(deadline-time.time())-60
assert left>300
assert shutil.disk_usage(r).free>1000*2**20
d.mkdir(exist_ok=True)
(d/'deadline').write_text(str(deadline))
assert not (d/'geometry-right').is_symlink()
print([(p.name,Path(p.read_text().strip()).exists()) for p in (d/'geometry-right').glob('*.ready')])
batch=d/'live-pace'
batch.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(f).is_absolute() and '..' not in Path(f).parts and f.endswith(('.py','.json')) for f in z.namelist())
 z.extractall(batch)
for f in src.glob('*.npz'):(batch/f.name).symlink_to(f)
p=subprocess.Popen(['timeout','-k','5',str(left),str(py),'runner.py'],env=env,cwd=batch,stdin=subprocess.DEVNULL,stdout=(batch/'runner.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid,batch,left)
print((d/'live/runner.log').read_text()[-260:])
print((d/'geometry-right/right.log').read_text()[-260:])
print([(x.name,sorted(f.name for f in x.iterdir())[:15]) for x in (r/'twig-calibration-20261216').glob('m3ed*') if x.is_dir()])
print('others',[(x.name,sorted(f.name for f in x.iterdir())[:15]) for x in (r/'twig-spatial-20261216').glob('m3ed*') if x.is_dir()])
