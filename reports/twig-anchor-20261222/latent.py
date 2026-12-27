"""Joint calibration with one log-depth variable or one/two disparity parameters."""
import numpy as np
from scipy.spatial.transform import Rotation
from rig import joint_packet as jp

def derivative(packet,rows,K,T,gain,r):
    zero=rows.copy();zero[:,6]=0.
    return jp._vision(packet,zero,K,T,gain)[0]-r

def solve(packet,gyro,rows,K,T,gain,start,noise,weights=None,*,normal_out=None,variance,fb=None,sigma=0.):
    # Derived from rig/joint_packet._solve with calibration columns. Same five IRLS iterations.
    assert noise.depth_rel==0 and noise.camera_y_angle is None
    r,J,A,edge=jp._vision(packet,rows,K,T,gain)
    n=len(rows)
    affine=np.ndim(variance)>0
    dim=12 if affine else 11
    H=np.zeros((n,2,dim))
    H[:,:,:3]=J*(1-2*edge)[:,None,None]
    H[:,:,3:6]=J*edge[:,None,None]
    H[:,:,9]=A
    H[:,:,10]=derivative(packet,rows,K,T,gain,r)
    if fb is not None:H[:,:,10]/=rows[:,6:7]*fb
    if affine:H[:,:,11]=H[:,:,10]*(rows[:,2:3]-K[0,2])/K[0,0]
    r=r-(J@start)*(edge==0)[:,None]
    R=Rotation.from_quat(packet[:,4:])
    dt=np.diff(packet[:,0])
    dg=gyro[:-1].inv()*gyro[1:]
    innov=(R[:-1]*dg*R[1:].inv()).as_rotvec()
    innov[0]+=start
    G=np.zeros((2,3,dim))
    G[0,:,:3]=np.eye(3);G[1,:,:3]=-np.eye(3);G[1,:,3:6]=np.eye(3)
    G[:,:,6:9]=R[:-1].as_matrix()*dt[:,None,None]
    G=G.reshape(-1,dim)/noise.gyro
    prior=G.T@G+np.diag([noise.angle**-2]*6+[noise.bias**-2]*3+[0.]*(dim-9))
    prior[10:,10:]+=np.linalg.inv(variance) if affine else 1/variance
    rhs=G.T@(innov.ravel()/noise.gyro)
    prior[3:6,3:6]+=np.eye(3)*(noise.end_weight-1)/noise.angle**2
    if sigma:
        # Project independent disparity noise onto optical displacement.
        u=H[:,:,10];a=np.linalg.norm(u,axis=1)
        v=u/np.maximum(a[:,None],1.e-12)
        scale=1.-1./np.hypot(1.,a*sigma/noise.pixel)
        W=np.eye(2)-scale[:,None,None]*v[:,:,None]*v[:,None,:]
        H=W@H;r=(W@r[:,:,None])[:,:,0]
    h=H.reshape(-1,dim);x=np.zeros(dim)
    for _ in range(5):
        e=r+H@x
        w=min(1.,noise.max_tracks/n)/(noise.pixel**2+(e*e).sum(1))
        if weights is not None:w*=weights
        ht=h.T*np.repeat(w,2)
        normal=prior+np.einsum('ik,kj->ij',ht,h)
        x=np.linalg.solve(normal,rhs-np.einsum('ik,k->i',ht,r.ravel()))
    if affine:
        assert normal_out is None
        return x[10:],np.linalg.inv(normal)[10:,10:]
    if normal_out is not None:
        normal_out[:]=normal[:10,:10]-np.outer(normal[:10,10],normal[10,:10])/normal[10,10]
    cov=np.linalg.inv(normal)
    return x[:10],np.array([x[10],cov[10,10],cov[9,10]/np.sqrt(cov[9,9]*cov[10,10])])

class Filter:
    def __init__(self):
        self.b=None;self.p=0.;self.steps=0;self.q=0.
    def update(self,rows,y):
        # Spatial clusters of one patch diameter.
        if len(y)==0:return 0.,0.,0.,0.,0.
        z=np.median(y)
        cells=(rows[:,2:4]//40).astype(int);idx=cells[:,0]+32*cells[:,1]
        _,inv=np.unique(idx,return_inverse=True)
        count=inv.max()+1
        # Replicated groups via 4 interleaved spatial tiles.
        groups=(cells[:,0]%2)+2*(cells[:,1]%2)
        med=[np.median(y[groups==j]) for j in np.unique(groups)]
        v=np.var(med,ddof=1)/len(med) if len(med)>1 else np.var(y)
        # Quantization of 1/16 px on center disparity.
        r=max(v,(1/16)**2/(12*count*np.median(rows[:,6]*self.fb)**2))
        if self.b is None:self.b=z;self.p=r
        else:
            # Positive part of historical excess variance of first differences.
            q=max(0.,self.q)
            pred=self.p+q
            self.b+=pred/(pred+r)*(z-self.b);self.p=pred*r/(pred+r)
            self.steps+=1;self.q+=((z-self.last)**2-r-self.r-self.q)/self.steps
        self.last=z;self.r=r
        return z,r,self.b,self.p,max(0.,self.q)
