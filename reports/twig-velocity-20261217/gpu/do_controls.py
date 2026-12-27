from pathlib import Path
import subprocess,time,shutil,os,sys,json
r=Path.home()/'vb'
d=r/'twig-velocity-20261217'
src=r/'twig-gyrogroup-20261216/n5'
py=Path.home()/'mamba/envs/leap/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
cpu=d/'cpu'
env.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(cpu))
if (d/'extra/cityfix/city-singleobserver-capture/window-input.npz').exists():
    script=cpu/'contrast.py'
    s=script.read_text()
    if "cityfix" not in s:script.write_text(s.replace("else 'extra')/n","else 'extra')/('cityfix' if n=='city' else n)"))
for batch in ('extra','capture'):
 for f in (d/batch).glob('*/*/window-input.npz'):
    n=f.parent.name.split('-')[0]
    if json.loads((f.parent/'state.json').read_text())['status']!='done':continue
    for cmd,tag in [('contrast','contrast'),('accel_controls','force')]:
        if (cpu/(tag+'-'+n+'.csv')).exists():continue
        p=subprocess.run(['nice','-n','10',str(py),cmd+'.py',n],cwd=cpu,env=env,capture_output=True,text=True)
        print(n,p.returncode,p.stdout[-510:],p.stderr[-710:])
        if p.returncode:break
print((d/'extra/extra.log').read_text()[-190:])
