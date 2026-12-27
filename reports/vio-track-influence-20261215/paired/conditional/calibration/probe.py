from pathlib import Path
import os,subprocess
r=Path.home()/'vb/twig-calibration-20261216'
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-u','-c',"""
from ranges import Remote,source
import numpy as np,h5py
ds='car_forest_tree_tunnel'
r=Remote(source(ds)+'_depth_gt.h5')
def show(k,a):
 if hasattr(a,'shape'):print(k,a.shape,a.dtype,a.chunks,a.compression)
with h5py.File(r,'r') as f:
 print(r.size,list(f),list(f.attrs))
 f.visititems(show)
 print(f['ts'][:6])
r=Remote(source(ds)+'_data.h5')
with h5py.File(r,'r') as f:
 for g in ['prophesee/left/calib','ovc/left/calib','ovc/imu/calib']:
  print(g,[(k,a[()]) for k,a in f[g].items() if a.size<25])
 print(f['ovc/ts'][:6])
"""],env=env,cwd=r/'m3ed-sand',check=True)
