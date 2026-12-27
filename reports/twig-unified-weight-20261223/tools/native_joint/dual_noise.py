"""One covariance per match. Inverse depths are in 1/m, image coordinates in px."""
import numpy as np
from scipy.spatial.transform import Rotation

def scales(rows, pixel, kind):
    c,p,h,ec,ep,eh,nominal=rows[:,7:14].T
    if kind=='sensor':
        return np.full(len(rows),pixel),nominal
    if kind=='central':
        c,p,h=ec,ep,eh
    valid=h>0
    var=np.maximum(0.,p*p-c*c)
    var=np.divide(var,h*h,out=np.zeros_like(var),where=valid)
    if kind in ('empirical','pixel','depth','central'):
        u=np.hypot(pixel,c) if kind!='depth' else np.full(len(rows),pixel)
        z=np.sqrt(var) if kind!='pixel' else np.zeros(len(rows))
        return u,z
    assert kind=='local'
    # Pooled scale of the neighbourhood is a conservative proxy, not a sensor calibration.
    return np.maximum(pixel,c),np.maximum(nominal,np.sqrt(var))

def whitening(direction,uv,rho,pixel):
    # W.T W = pixel^2 * (uv^2 I + rho^2 J J.T)^(-1)
    v=direction*(rho/uv)[:,None]
    length=np.sqrt(1+np.einsum('ij,ij->i',v,v))
    W=np.eye(2)-v[:,:,None]*v[:,None,:]/(length*(length+1))[:,None,None]
    return W*(pixel/uv)[:,None,None]

def apply(packet,rows,K,T,gain,noise,r,H,kind):
    R=Rotation.from_quat(packet[:,4:])
    cam=R.as_matrix()@T[:3,:3]
    pos=packet[:,1:4]*gain+R.apply(T[:3,3])
    i,j=rows[:,:2].astype(int).T
    d=np.einsum('nji,nj->ni',cam[j],pos[i]-pos[j])
    J=d[:,:2]*np.diag(K)[:2]-d[:,2:]*(rows[:,4:6]-K[:2,2])
    u,z=scales(rows,noise.pixel,kind)
    W=whitening(J,u,z,noise.pixel)
    return np.einsum('nij,nj->ni',W,r),np.einsum('nij,njk->nik',W,H)
