from pathlib import Path
import tempfile,subprocess,sys,os,zipfile,io
q=Path.home()/'vb'
d=q/'twig-spatial-20261216'
r=d/'m3ed-sand'
assert (r/'ready').is_file()
with tempfile.TemporaryDirectory(dir=d) as f:
 w=Path(f)
 (w/'camera_offset.py').write_bytes(sys.stdin.buffer.read())
 code="""import tempfile, runner
from rgbd_inputs import RGBDSequence
from pathlib import Path
from tools.native_joint.stereo_input import StereoReader
from camera_offset import apply_camera_offset
import json
import numpy as np
apply_camera_offset()
with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
 runner.private=temp
 for p in (runner.r/'twig-spatial-20261216/m3ed-sand/images', Path(runner.shorten(runner.r/'tracked-depth-bench-20261116/runs/prepared/m3ed',1))):
    s=RGBDSequence(p,z_min=.3,z_max=31.728,sigma_abs_m=.03,sigma_rel=.02,max_dt_ms=0,missing_policy='error',edge_relative=.1,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5)
    src=Path(s.manifest['source']['asl'])
    v=StereoReader(s,src/'mav0/cam1/data')
    item=s.manifest['frames'][0]
    rho,weight=v.load(item['image_timestamp_ns'],item['image'])
    print('ok',len(s.rows),s.identity['manifest_sha256'],np.median(rho[weight>0]))
"""
 env=dict(os.environ,PYTHONPATH=f'{d}/n26:{q}/balanced-20261213/balanced:{q}/talk-live-v3/m3ed/late:{q}/joint-native-packet-20261212/runtime:{q}/m3ed-tight-gyro-gpu-20261208/deps',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
 subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',code],check=True,cwd=w,env=env)
