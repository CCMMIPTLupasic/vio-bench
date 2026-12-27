from pathlib import Path
import subprocess,sys,os,zipfile,io,time,json
r=Path.home()/'vb/twig-calibration-20261216'
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(Path(k).name==k and k.endswith(('.py','.json','.npz')) for k in z.namelist())
 job=json.loads(z.read('cpu.json'));key=job['key']
 assert key.isalnum()
 d=r/key;d.mkdir()
 z.extractall(d)
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
left=int(float((r/'deadline').read_text())-time.time())
assert left>120
p=subprocess.Popen(['timeout','-k','5',str(min(6500,left)),str(Path.home()/'mamba/envs/leap/bin/python'),'-u',*job['args']],cwd=d,env=env,stdin=subprocess.DEVNULL,stdout=(r/(key+'.log')).open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(key,p.pid)
