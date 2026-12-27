"""Location of the APE change under a single SE3 alignment per trajectory."""
from ape_metric import pairs,norm,align
from experiment import save
from scipy.spatial.transform import Rotation
import numpy as np
z=np.load('data/m3ed.npz')
def errors(m):
    p=np.load('ct/m3ed-'+m+'.npz')['path']
    j,i=pairs(p[:,0],z['gt'])
    gt=z['gt'][i,1:4]
    est=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(z['lever'])
    return p[j,0]-p[0,0],norm(align(est,gt)-gt)**2
t,a=errors('base')
_,b=errors('pair_cross')
rows=[]
for s in np.arange(0,t.max(),15):
    ix=(t>=s)&(t<s+15)
    rows.append(dict(start_s=s,n=ix.sum(),base=np.sqrt(a[ix].mean()),pair_cross=np.sqrt(b[ix].mean()),sse_reduction=(a[ix]-b[ix]).sum()))
save('segments',rows)
