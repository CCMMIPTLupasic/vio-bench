"""Fallback for poorly constrained stereo offset. Same units as track_weight."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from track_weight import motion_weights
from angles import fused

def rescue(pts,U,K,C,fb,trans,weighted=False,minimum=8):
    result=[]
    f=np.diag(K)[:2]
    for j,(obs,rot,T) in enumerate(zip(pts,[U,U.T],trans)):
        obs=obs[(obs[:,6]>0.) & np.isfinite(obs[:,2:7]).all(1)]
        if len(obs)<minimum:return
        x,y,h=obs[:,2:4],obs[:,4:6],obs[:,6]
        w=motion_weights(x,y,h,K,rot,T,fb)[0] if weighted else np.ones(len(h))
        X=R.from_matrix(rot).apply(np.c_[(x-K[:2,2])/f,np.ones(len(x))])
        Y=(y-K[:2,2])/f
        M=np.zeros((len(x),2,3))
        M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-Y*f
        A=np.cross(X[:,None,:],M)/f.mean()
        B=M*(h*fb)[:,None,None]
        J=np.concatenate([B,A],axis=-1)
        z=np.einsum('ijk,ik->ij',M,X)
        # Keep the calibrated disparity fixed. Estimate the 6 motion parameters.
        p=np.zeros(6)
        H0=np.diag([0.,0.,0.,1.,1.,1.])
        for i in range(7):
            e=z+J@p
            D=M@p[:3]
            q=.3**2/(.6**2+.3**2*(D*D).sum(1))
            WJ=(J-np.einsum('ij,ik,i->ijk',D,np.einsum('ij,ijk->ik',D,J),q))/.6**2
            d2=((e*e).sum(1)-q*(e*D).sum(1)**2)/.6**2
            lam=w/(1.+d2/(16 if i<3 else 4)) if i else 1./(4.+(h*fb)**2)
            H=np.einsum('ijk,ijl,i->kl',J,WJ,lam)+H0
            b=-np.einsum('ijk,ij,i->k',WJ,z,lam)
            try:p=np.linalg.solve(H,b)
            except np.linalg.LinAlgError:return
        if not np.isfinite(p).all() or np.sum(d2<9)<minimum:return
        rot=R.from_rotvec(p[3:]/f.mean())*R.from_matrix(rot)
        result.append(C*(rot if j else rot.inv())*C.inv())
    return fused(*result)
