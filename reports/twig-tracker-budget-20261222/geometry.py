import numpy as np
from scipy.spatial.transform import Rotation,Slerp
def geometry(n):
    obs=np.load('inputs/'+n+'-obs.npz')
    gt=np.load('inputs/'+n+'-klt.npz')['gt']
    t=obs['t'];T=obs['T'];K=obs['K']
    q=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
    p=np.column_stack([np.interp(t,gt[:,0],x)for x in gt[:,1:4].T])+q.apply(T[:3,3])
    q=q*Rotation.from_matrix(T[:3,:3])
    B=(q[1:].inv()*q[:-1]).as_matrix()
    r=q[1:].inv().apply(p[:-1]-p[1:])
    a=np.load('inputs/'+n+'-pixels.npz')['a'].astype(float)
    v=a[(a[:,11]>0)&(a[:,12]>0)&(a[:,6]<.5)]
    i=v[:,0].astype(int)
    f=np.diag(K)[:2];c=K[:2,2]
    u=np.c_[(v[:,1:3]-c)/f,np.ones(len(v))]
    y=np.c_[(v[:,3:5]-c)/f,np.ones(len(v))]
    x=np.einsum('nij,nj->ni',B[i],u)
    jac,signed,normal=derivatives(x,y,r[i],f)
    np.testing.assert_allclose(signed,v[:,9],atol=.0002,rtol=1.e-5)
    return jac,signed,v,normal

def derivatives(x,y,r,f):
    """Normalized epipolar distance for unit-z bearings and left increments on rotation."""
    y=y.copy()
    line=np.cross(r,x)
    length=np.linalg.norm(line[:,:2]/f,axis=1)
    signed=np.sum(line*y,axis=1)/length
    y[:,:2]-=signed[:,None]*line[:,:2]/f**2/length[:,None]
    jac=np.column_stack([np.cross(x,np.cross(y,r)),np.cross(x,y)])/length[:,None]
    return -jac,-signed,-line[:,:2]/f/length[:,None]
