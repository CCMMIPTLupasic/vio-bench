from scipy.spatial.transform import Rotation,Slerp
from tools.native_joint.motion_bias import integrate
import numpy as np
def geometry(data):
    meta=data['meta'];src=data['src']; coords=data['coords'];counts=data['count']
    obs=np.load('inputs/m3ed-obs.npz')
    K=obs['K'];T=obs['T'];g=np.load('inputs/m3ed-klt.npz')['gt']
    pairs,ix,cnt=np.unique(np.c_[meta['source_s'],meta['target_s']],axis=0,return_counts=True,return_inverse=True)
    a,b=pairs.T
    ix=ix.ravel()
    t=np.unique(pairs.ravel())
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    cam=Rotation.from_matrix(T[:3,:3])
    rgb=body*cam
    gyro=integrate(t,obs['stamps'],obs['rates'])*cam
    p=np.column_stack([np.interp(t,g[:,0],col)for col in g[:,1:4].T])+body.apply(T[:3,3])
    i,j=t.searchsorted(a),t.searchsorted(b)
    displacement=rgb[j].inv().apply(p[i]-p[j])
    baseline=np.linalg.norm(displacement,axis=1)
    target=displacement/np.maximum(1e-10,baseline[:,None])
    ok=(cnt>=20)&(baseline>=.1)
    f=np.diag(K)[:2]
    def rays(v):return np.c_[(v-K[:2,2])/f,np.ones(len(v))]
    return ix,i,j,t,rays,gyro,rgb,p,ok,target,f

