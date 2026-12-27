from pathlib import Path
import subprocess,sys,os,zipfile,io
q=Path.home()/'vb'
d=q/'twig-spatial-20261216'
r=d/'m3ed-sand'
assert (r/'ready').is_file()
w=d/'test-sand'
w.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:(w/'prepare_sand.py').write_bytes(z.read('prepare_sand.py'))
code="""from prepare_sand import prepare
from parallel_rgbd import RGBDSequence
from pathlib import Path
p,n=prepare('sand',Path.cwd())
s=RGBDSequence(p,z_min=.3,z_max=31.728,sigma_abs_m=.03,sigma_rel=.02,max_dt_ms=0,missing_policy='error',edge_relative=.1,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5)
print('ok',n,len(s.rows),s.identity['manifest_sha256'])
"""
env=dict(os.environ,PYTHONPATH=f'{q}/talk-live-v2/garden/fast:{q}/joint-native-packet-20261212/runtime:{q}/m3ed-tight-gyro-gpu-20261208/deps',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',code],check=True,cwd=w,env=env)
