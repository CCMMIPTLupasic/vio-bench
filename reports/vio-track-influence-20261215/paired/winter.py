"""Sensor displacement relative to t=80 s on the selected FoMo shadow segment."""
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

d=Path(__file__).parent
with np.load(d.parents[1]/'vio-window-study-20261212/winter.npz') as ref:gt=ref['gt'];r=ref['lever']
z=zipfile.ZipFile(sys.argv[1])
res={}
plot={}
time=np.linspace(80,87,141)
def extract(t,x):
    if not t[0]<=80<87<=t[-1] or np.diff(t[(t>=79.9)&(t<=87.1)]).max()>.6:
        raise ValueError('Gap')
    a=np.stack([np.interp(time,t,c) for c in x.T],1)
    return np.linalg.norm(a-a[0],axis=1)
for p in z.namelist():
    if 'winter-' not in p or not p.endswith('live.txt'):continue
    data=np.loadtxt(io.BytesIO(z.read(p)))
    t=data[:,0]-data[0,0]
    x=data[:,1:4]+Rotation.from_quat(data[:,4:8]).apply(r)
    plot['GT']=extract(gt[:,0]-data[0,0],gt[:,1:4])
    plot[p.split('/')[1].split('-')[1]]=extract(t,x)
for k,x in plot.items():res[k]=float(x[-1])
print(res)
(d/'winter.json').write_text(json.dumps(res,indent=2))
np.savez(d/'winter-plot.npz',time=time,**plot)
