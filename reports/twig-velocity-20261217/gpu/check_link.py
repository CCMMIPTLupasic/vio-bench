from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import io,zipfile
f=d/'matched'
f.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in z.namelist())
 z.extractall(f)
cpu=d/'cpu'
with (f/'linktest.csv').open('w') as stream:
 for i,q in enumerate(sorted(cpu.glob('linktest-*.csv'))):
    stream.writelines(q.read_text().splitlines(True)[int(i>0):])
with zipfile.ZipFile(f/'captured.zip','w') as z:
 for batch in ('extra','capture'):
    for path in (d/batch).glob('*/*/window-input.npz'):
        scene=path.parent.parent
        name=path.parent.name.split('-')[0]
        if not (path.parent/'live.txt').exists():continue
        for p in (path,path.parent/'live.txt',scene/(name+'.npz')):
            z.write(p,str(p.relative_to(d)).replace('extra/cityfix/','extra/city/'))
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(f)+':'+str(cpu))
p=subprocess.run(['nice','-n','10',str(py),'validate_link.py'],cwd=f,env=env,capture_output=True,text=True)
print(p.stdout[-820:],p.stderr[-760:]);raise SystemExit(p.returncode)
