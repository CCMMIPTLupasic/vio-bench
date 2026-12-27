from pathlib import Path
import numpy as np,json,hashlib
from scipy.spatial.transform import Rotation,Slerp
root=Path('../vio-track-influence-20261215/final')
x=np.genfromtxt(root/'m3ed-revision-error.csv',names=True,delimiter=',')
s,t,pid,pred=(x[k].astype(int)for k in ('source','target','point_id','prediction'))
N=len(x)
coords=np.full((N,6,2),np.nan);src=np.zeros((N,2));count=np.zeros(N,int)
for file in json.loads((root/'cache-provenance.json').read_text()):
    path=Path(file['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==file['sha256']
    last=int(path.stem.split('_')[-1])-1
    first=last-11
    ix=np.flatnonzero((s>=first)&(t<=last)&(last<=pred))
    if not len(ix):continue
    z=np.load(path)
    col=(s[ix]-first)//2*100+pid[ix]%100
    row=t[ix]-first
    q=z['queries'][0,col]
    np.testing.assert_array_equal(q[:,0],s[ix]-first)
    if (count[ix]>0).any():np.testing.assert_allclose(q[count[ix]>0,1:],src[ix[count[ix]>0]],atol=.0001)
    src[ix]=q[:,1:]
    valid=z['visibility'][0,row,col]>.5
    k=ix[valid]
    coords[k,count[k]]=z['tracks'][0,row[valid],col[valid]]
    count[k]+=1
np.testing.assert_array_equal(count,x['revisions'])
g=np.load('inputs/m3ed-klt.npz')['gt']
obs=np.load('inputs/m3ed-obs.npz');K=obs['K'];T=obs['T']
def pose(ts):
    R=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(ts)
    p=np.column_stack([np.interp(ts,g[:,0],v)for v in g[:,1:4].T])+R.apply(T[:3,3])
    return p,R*Rotation.from_matrix(T[:3,:3])
a,U=pose(x['source_s']);b,V=pose(x['target_s'])
r=V.inv().apply(a-b)
inv=np.linalg.inv(K)
ray=np.einsum('ij,nj->ni',inv,np.c_[src,np.ones(N)])
line=np.einsum('ji,nj->ni',inv,np.cross(r,V.inv().apply(U.apply(ray))))
line/=np.linalg.norm(line[:,:2],axis=1)[:,None]
err=abs((coords[np.arange(N),count-1]*line[:,:2]).sum(1)+line[:,2])
print('max repro error',abs(err-x['GT_epipolar_error_px']).max())
np.testing.assert_allclose(err,x['GT_epipolar_error_px'],atol=1.e-6,rtol=0.)
np.savez_compressed('inputs/ct3',coords=coords,line=line,count=count,src=src,meta=x)
