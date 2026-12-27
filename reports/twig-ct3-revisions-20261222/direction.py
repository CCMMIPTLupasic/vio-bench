"""Fixed rotation two-view translation axis. Fitted from pixel bearings only."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from tools.native_joint.motion_bias import integrate
def estimate(x,y,f,weight,ix,n):
    cross=np.cross(x,y)
    outer=np.einsum('ni,nj->nij',cross,cross).reshape(len(x),9)
    w=weight
    for j in range(7):
        N=np.stack([np.bincount(ix,q*w,minlength=n)for q in outer.T],axis=1).reshape(n,3,3)
        v=np.linalg.eigh(N)[1][:,:,0]
        if j==6:return v
        dot=np.sum(cross*v[ix],axis=1)
        h=np.cross(v[ix],x)[:,:2]/f
        # IRLS on the point-to-epipolar-line distance, Cauchy scale 1 pixel.
        w=weight/np.maximum(np.sum(h*h,axis=1)+dot**2,1e-16)
