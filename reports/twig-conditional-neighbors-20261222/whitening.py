"""Per-axis relative uncertainty for TWIG's existing robust kernel."""
import numpy as np

def whitener(scales,par):
    scales=np.asarray(scales,float)
    if scales.shape!=(len(par),2) or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError('Expected positive scales in cross, along order')
    v=1./scales
    v/=np.sqrt(np.mean(v**2,axis=0))
    u=par/np.maximum(np.linalg.norm(par,axis=1)[:,None],1.e-10)
    return (np.eye(2)*v[:,0,None,None]+
            (v[:,1]-v[:,0])[:,None,None]*u[:,:,None]*u[:,None,:])

def shift_target(packet,rows,K,T,gain,delta,project):
    """Retain a normal shift only if requested. No reference motion is needed."""
    from scipy.spatial.transform import Rotation
    if project:
        R=Rotation.from_quat(packet[:,4:])
        cam=R.as_matrix()@T[:3,:3]
        center=packet[:,1:4]*gain+R.apply(T[:3,3])
        i,j=rows[:,:2].astype(int).T
        ray=np.c_[(rows[:,2:4]-K[:2,2])/np.diag(K)[:2],np.ones(len(rows))]
        world=np.einsum('nij,nj->ni',cam[i],ray)
        normal=np.einsum('nji,nj->ni',cam[j],np.cross(center[i]-center[j],world))
        normal=normal[:,:2]/np.diag(K)[:2]
        normal/=np.maximum(1.e-12,np.linalg.norm(normal,axis=1)[:,None])
        delta=normal*(delta*normal).sum(1)[:,None]
    fixed=rows.copy()
    fixed[:,4:6]-=delta
    return fixed
