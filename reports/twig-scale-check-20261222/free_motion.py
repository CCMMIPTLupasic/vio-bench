"""Profile out translation separately for calibration. Motion uses the original gain model."""
import numpy as np
from scipy.spatial.transform import Rotation
from rig import joint_packet as jp
from latent import derivative

def terms(p,rows,K,T,gain,kind):
    r,J,A,edge=jp._vision(p,rows,K,T,gain)
    R=Rotation.from_quat(p[:,4:])
    cam=R.as_matrix()@T[:3,:3]
    i,j=rows[:,:2].astype(int).T
    D=cam[j,:,:2]*np.diag(K)[:2]-cam[j,:,2:]*(rows[:,4:6]-K[:2,2])[:,None,:]
    translation=D.transpose(0,2,1)*rows[:,6:7,None]*(i-j)[:,None,None]
    if kind=='free':
        motion=np.concatenate((translation*(1-edge[:,None,None]),translation*edge[:,None,None]),axis=2)
    elif kind=='parallel':
        motion=translation*np.diff(p[:,0])[edge,None,None]
    elif kind=='two':
        motion=A[:,:,None]*np.column_stack((1-edge,edge))[:,None,:]
    elif kind=='gain':
        motion=A[:,:,None]
    else:raise ValueError(kind)
    return r,J,edge,motion,R

def fit(p,gyro,rows,K,T,gain,start,noise,weights,variance,fb,kind):
    r,J,edge,M,R=terms(p,rows,K,T,gain,kind)
    n=len(rows);m=11+M.shape[-1]
    H=np.zeros((n,2,m))
    H[:,:,:3]=J*(1-2*edge)[:,None,None]
    H[:,:,3:6]=J*edge[:,None,None]
    H[:,:,9:-2]=M
    H[:,:,-2]=derivative(p,rows,K,T,gain,r)/(rows[:,6:7]*fb)
    H[:,:,-1]=H[:,:,-2]*(rows[:,2:3]-K[0,2])/K[0,0]
    r=r-(J@start)*(edge==0)[:,None]
    dt=np.diff(p[:,0])
    dg=gyro[:-1].inv()*gyro[1:]
    innov=(R[:-1]*dg*R[1:].inv()).as_rotvec()
    innov[0]+=start
    G=np.zeros((2,3,m));G[0,:,:3]=np.eye(3);G[1,:,:3]=-np.eye(3);G[1,:,3:6]=np.eye(3)
    G[:,:,6:9]=R[:-1].as_matrix()*dt[:,None,None]
    G=G.reshape(-1,m)/noise.gyro
    prior=G.T@G+np.diag([noise.angle**-2]*6+[noise.bias**-2]*3+[0.]*(m-9))
    prior[-2:,-2:]+=np.linalg.inv(variance)
    rhs=G.T@(innov.ravel()/noise.gyro)
    prior[3:6,3:6]+=np.eye(3)*(noise.end_weight-1)/noise.angle**2
    u=H[:,:,-2];a=np.linalg.norm(u,axis=1)
    v=u/np.maximum(a[:,None],1.e-12)
    W=np.eye(2)-(1.-1./np.hypot(1.,a*.5/noise.pixel))[:,None,None]*v[:,:,None]*v[:,None,:]
    H=W@H;r=(W@r[:,:,None])[:,:,0]
    h=H.reshape(-1,m);x=np.zeros(m)
    for _ in range(5):
        e=r+H@x
        w=min(1.,noise.max_tracks/n)*weights/(noise.pixel**2+(e*e).sum(1))
        ht=h.T*np.repeat(w,2)
        normal=prior+np.einsum('ik,kj->ij',ht,h)
        b=rhs-np.einsum('ik,k->i',ht,r.ravel())
        try:x=np.linalg.solve(normal,b)
        except np.linalg.LinAlgError:return np.zeros(2),variance
    if np.linalg.cond(normal)>1.e12:return np.zeros(2),variance
    return x[-2:],np.linalg.inv(normal)[-2:,-2:]
