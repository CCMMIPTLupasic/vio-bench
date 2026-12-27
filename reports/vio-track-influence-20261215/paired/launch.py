from pathlib import Path
import io,sys,time,os,zipfile,subprocess
r=Path.home()/'vb/twig-ablation-20261215'
d=r/sys.argv[1] if len(sys.argv)>1 else r/'main'
d.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(Path(x).name==x and x.endswith(('.py','.json','.npz')) for x in z.namelist())
 z.extractall(d)
deadline=r/'deadline'
if not deadline.exists(): deadline.write_text(str(time.time()+9*3600-120))
left=int(float(deadline.read_text())-time.time())
assert left>120
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r.parent/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
p=subprocess.Popen(['timeout','-k','5',str(left),str(Path.home()/'mamba/envs/leap/bin/python'),'runner.py'],env=env,cwd=d,stdin=subprocess.DEVNULL,stdout=(d/'runner.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid,d,left)
