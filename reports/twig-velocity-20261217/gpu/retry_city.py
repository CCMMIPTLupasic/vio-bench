from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import zipfile
base=d/'extra'; original=base/'city'; target=base/'cityfix'
target.mkdir()
for name in ['prepare_sand.py','tracking_log.py','evaluation.py','runner.py','hook.py','start.py','capture_hook.py','jobs.json','stage.zip']:
    shutil.copyfile(original/name,target/name)
shutil.copytree(original/'tools',target/'tools',ignore=shutil.ignore_patterns('__pycache__'))
record=json.loads((r/'twig-calibration-20261216/m3ed-city/city-input.json').read_text())
k=record['calibration']
assert k['fx']==k['fy'] and k['cx']==319.5 and k['cy']==199.5
s=(original/'hook.py').read_text().replace('63.45581447888104',repr(k['fx']*k['baseline_m'])).replace('528.7270596151636',repr(k['fx']))
(target/'hook.py').write_text(s)
q=(target/'runner.py').read_text().replace("twig-velocity-20261217","twig-velocity-ucity-20261217")
(target/'runner.py').write_text(q)
job=(base/'extras.py').read_text().split('while time.time()<float(')[0].replace('src=root/ds',"src=root/'cityfix'").replace("assert states==['done']*3","assert states==['done']*4")
job+="""
while not (r/'capture/batch.log').read_text().endswith('finished\\n'):
    if (root/'stop').exists() or time.time()>1797544100:raise SystemExit
    time.sleep(20)
run('city')
"""
compile(job,'cityfix.py','exec')
(base/'cityfix.py').write_text(job)
p=subprocess.Popen(['timeout','-k','5',str(int(1797546500-time.time())),str(py),'cityfix.py'],env=env,cwd=base,stdin=subprocess.DEVNULL,stdout=(base/'cityfix.log').open('x'),stderr=subprocess.STDOUT,start_new_session=True)
print(p.pid)
print((base/'extra.log').read_text()[-300:])
print([(f.parent.name,f.stat().st_size) for f in base.glob('*/*/window-input.npz')])
