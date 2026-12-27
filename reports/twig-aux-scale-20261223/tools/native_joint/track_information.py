"""Experimental stereo uncertainty for the three-pose Observer update."""
import numpy as np
from scipy.spatial.transform import Rotation
def augment(packet,rows,K,T,gain,start,noise,r,H,variant):
    # Project an uncertain source disparity into pixel and target-disparity residuals.
    from .joint_packet import _cross
    B=float(rows[0,11])  # focal length times stereo baseline, px m
    sigma=.5
    i,j=rows[:,:2].astype(int).T
    f=np.diag(K)[:2];pp=K[:2,2]
    R=Rotation.from_quat(packet[:,4:])
    cam=R.as_matrix()@T[:3,:3]
    arm=R.apply(T[:3,3])
    pos=packet[:,1:4]
    dx=pos[i]-pos[j]
    trans=gain*dx+arm[i]-arm[j]
    ray=np.c_[(rows[:,2:4]-pp)/f,np.ones(len(i))]
    src=np.einsum('nij,nj->ni',cam[i],ray)
    rho=rows[:,6]
    c=cam[j,:,2]
    a=np.einsum('nji,nj->ni',cam[j],trans)
    jd=(a[:,:2]*f-a[:,2:]*(rows[:,4:6]-pp))/B
    if variant in ('paired','paired_local','target_only'):
        D=rows[:,7]
        valid=D>0
        factor=valid*noise.pixel/sigma
        world=src+rho[:,None]*trans
        depth=D*np.sum(c*world,axis=1)-rho*B
        u=src+rho[:,None]*(arm[i]+.5*gain*dx)
        J=np.einsum('ni,nij->nj',c,_cross(u))*(D*(j-i))[:,None]
        A=D*rho*np.sum(c*dx,axis=1)
        edge=np.minimum(i,j)
        depth=depth-np.sum(J*start,axis=1)*(edge==0)
        G=np.zeros((len(i),10))
        G[:,:3]=J*(1-2*edge)[:,None]
        G[:,3:6]=J*edge[:,None]
        G[:,9]=A
        H=np.concatenate([H,(factor[:,None]*G)[:,None,:]],axis=1)
        r=np.c_[r,depth*factor]
        jd=np.c_[jd,(D*a[:,2]/B-1.)*factor]
    if variant!='target_only':
        v=jd*(sigma/noise.pixel)
        length=np.sqrt(1+(v*v).sum(1))
        W=np.eye(v.shape[1])-v[:,:,None]*v[:,None,:]/(length*(length+1))[:,None,None]
        r=np.einsum('nij,nj->ni',W,r)
        H=np.einsum('nij,njk->nik',W,H)
    return r,H

def angular(packet,main,others,K,T,gain,start,near=True,seed=None):
    """Eliminate inverse depth from additional matches. Freeze gain at this linearization."""
    from .joint_packet import _vision
    from scipy.spatial import cKDTree
    inside=None
    if near and len(others):
        def keys(r):return np.c_[r[:,2:4],r[:,:2]*1000]
        distances=cKDTree(keys(main)).query(keys(others))[0]
        inside=distances<=60
    z=others.copy()
    z[:,6]=0.
    rot=_vision(packet,z,K,T,gain)[0]
    z[:,6]=1.
    h=_vision(packet,z,K,T,gain)[0]-rot
    mag=np.linalg.norm(h,axis=1)
    rho=-np.sum(h*rot,axis=1)/np.maximum(1.e-12,mag**2)
    good=(rho>0)&(mag>1.e-5)
    if inside is not None:
        if seed is None:good &= inside
        else:
            rng=np.random.default_rng([seed,int(round(packet[0,0]*1000))%2**32])
            take=np.zeros(len(z),bool)
            keys=z[:,0]*3+z[:,1]
            for k in np.unique(keys):
                candidates=np.flatnonzero(good&(keys==k))
                count=inside[candidates].sum()
                take[rng.choice(candidates,count,replace=False)]=True
            assert take.sum()==(good&inside).sum()
            good=take
    z=z[good]
    z[:,6]=rho[good]
    n=h[good,::-1]*[1,-1]/mag[good,None]
    r,J,A,edge=_vision(packet,z,K,T,gain)
    v=np.einsum('ni,nij->nj',n,J)
    err=np.sum(r*n,axis=1)-np.sum(v*start,axis=1)*(edge==0)
    L=np.zeros((len(z),10))
    L[:,:3]=v*(1-2*edge)[:,None]
    L[:,3:6]=v*edge[:,None]
    if enable:
        L[:,9]=np.sum(n*A,axis=1)
        if len(z): sensitivities.append(abs(gain*L[:,9])*.01)
    return err,L

enable=False
sensitivities=[]
