from pathlib import Path
import os,subprocess
r=Path.home()/'vb/twig-calibration-20261216'
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-u','-c',"""
from ranges import Remote,source
import numpy as np,h5py,requests
ds='car_urban_day_ucity_small_loop'
r=Remote(source(ds)+'_data.h5')
with h5py.File(r,'r') as f:
 t=f['ovc/ts'][:]
 print(len(t),t[0],t[-1],np.diff(t).max(),f['ovc/left/calib/intrinsics'][:],f['ovc/left/data'].shape)
"""],env=env,cwd=r/'m3ed-sand',check=True)
