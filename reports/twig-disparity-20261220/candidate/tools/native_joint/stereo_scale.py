"""Causal rectified stereo zero-point estimation using tracked bearings and gyro rotations."""
from collections import deque
import numpy as np


def solve_pair(A, B, disparity, K, rotation, *, parallax=6., noise=.3, flow=.6,
               correct_rotation=False, min_points=20, iters=7, model="stereo", z_floor=.00618, z_quad=.00330):
    """Fit translation and one disparity zero point to a pair of views.

    With x and y normalized rays in the first and second view, the projected
    residual is F[I|-y] (R x + (d+b) t/fB). Whiten along and across the
    projected translation separately. A completely flat scene has no offset
    information after eliminating translation.
    """
    if model not in ("stereo","z","inverse"):raise ValueError("Invalid depth model")
    if len(A)<min_points:return None
    f=np.diag(K)[:2]
    x=((A-K[:2,2])/f)@rotation[:,:2].T+rotation[:,2]
    y=(B-K[:2,2])/f
    z=(x[:,:2]-x[:,2:]*y)*f
    k=(np.linalg.norm(z,axis=1)>parallax)&(disparity>0)&np.isfinite(disparity)
    if k.sum()<min_points:return None
    d=disparity[k].astype(float)
    # For RGB-D the input `disparity` is measured inverse Z (1/m). Optimize in
    # dimensionless steps of 10 cm or 0.01 inverse metres and return SI units.
    unit={"stereo":1.,"inverse":.01,"z":.10}[model]
    if model!="stereo":
        metres=1./d
        noise=100.*np.hypot(z_floor*d*d,z_quad)
        d=100.*d
    if np.ptp(np.percentile(d,[15,85]))<1.:return None
    x=x[k];y=y[k];z=z[k]
    M=np.zeros((len(d),2,3))
    M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-y*f
    if correct_rotation:
        W=np.zeros((len(d),3,3))
        W[:,0,1]=x[:,2];W[:,0,2]=-x[:,1];W[:,1,2]=x[:,0]
        W-=W.transpose(0,2,1).copy()
        L=(M@W)/f.mean()
        prior=np.diag([0.,0.,0.,1.,1.,1.,0.])
        omega=np.zeros(3)
    else:prior=np.zeros((4,4))
    # Initialize with bounded influence, including observations with small disparities.
    weights=1./(d*d+4.)
    b=0.
    D=M*d[:,None,None]
    H=np.einsum('ijk,ijl,i->kl',D,D,weights)
    g=-np.einsum('ijk,ij,i->k',D,z,weights)
    try:t=np.linalg.solve(H,g)
    except np.linalg.LinAlgError:return None
    for j in range(iters):
        u=M@t
        if model=="z":
            if np.min(metres+b*unit)<=.10:return None
            corrected=100./(metres+b*unit)
            derivative=-unit*corrected**2/100.
            u_b=u*derivative[:,None]
        else:
            corrected=d+b
            u_b=u
        D=M*corrected[:,None,None]
        r=z+u*corrected[:,None]
        if correct_rotation:
            r=r+L@omega
            J=np.concatenate([D,L,u_b[:,:,None]],axis=-1)
            state=np.r_[t,omega,b]
        else:
            J=np.concatenate([D,u_b[:,:,None]],axis=-1)
            state=np.r_[t,b]
        # Woodbury form of (sigma_u^2 I + sigma_d^2 uu^T)^-1
        uu=noise**2/(flow**2+noise**2*(u*u).sum(1))
        wr=(r-u*(uu*(u*r).sum(1))[:,None])/(flow**2)
        wJ=(J-np.einsum('ij,ik,i->ijk',u,np.einsum('ij,ijk->ik',u,J),uu))/(flow**2)
        r2=(r*wr).sum(1)
        w=1/(1+r2/(16 if j<2 else 4))
        H=np.einsum('ijk,ijl,i->kl',J,wJ,w)+prior
        g=-np.einsum('ijk,ij,i->k',J,wr,w)-prior@state
        try:
            v=np.linalg.solve(H[:-1,:-1],H[:-1,-1])
            info=H[-1,-1]-v@H[:-1,-1]
            if info<.1:return None
            delta=np.clip((g[-1]-v@g[:-1])/info,-1.5,1.5)
            step=np.linalg.solve(H[:-1,:-1],g[:-1]-H[:-1,-1]*delta)
        except np.linalg.LinAlgError:return None
        b+=delta;t+=step[:3]
        if correct_rotation:omega+=step[3:]
        if abs(b)>6:return None
    if not np.isfinite(b) or (r2<9).sum()<min_points or info<1:return None
    return float(b*unit),float(info/unit**2)


from scipy.spatial.transform import Rotation

def relative_rotation(t0,t1,stamps,omega,T):
    lo=np.searchsorted(stamps,t0,side='right')-1
    hi=np.searchsorted(stamps,t1,side='left')
    if lo<0 or t1<=t0 or hi<=lo or t1-stamps[hi-1]>.05:return None
    dt=np.diff(np.r_[t0,stamps[lo+1:hi],t1])
    if dt.max()>.05:return None
    matrices=Rotation.from_rotvec(omega[lo:hi]*dt[:,None]).as_matrix()
    U=T[:3,:3]
    R=U.T
    for M in matrices:R=R@M
    return (R@U).T

class StereoScale:
    """One bounded fractional step correction per completed three-frame packet.

    fb is focal length in pixels times baseline in metres. applied_offset is
    the disparity offset already included in the observed inverse depths.
    This does not update the stereo calibration or change any tracks.
    """
    def __init__(self, fb, applied_offset):
        if not np.isfinite([fb, applied_offset]).all() or fb <= 0.:
            raise ValueError("Invalid stereo parameters")
        self.fb, self.reference = fb, applied_offset
        self.history = deque()
        self.last = -np.inf

    def update(self, rows, clock, stamps, rates, T, K):
        t = clock[2]
        if not (clock[0] < clock[1] < t and t > self.last):
            raise ValueError("Invalid packet time")
        if t - self.last >= 1.:
            self.history.clear()
        self.last = t
        while self.history and t - self.history[0][0] > 10.:
            self.history.popleft()
        if rows is None or not len(rows):
            return 0.
        votes = []
        for j in (0, 1):
            rot = relative_rotation(clock[j], clock[j+1], stamps, rates, T)
            if rot is None:
                continue
            for i, k, relative in ((j, j+1, rot), (j+1, j, rot.T)):
                obs = rows[(rows[:, 0] == i) & (rows[:, 1] == k)]
                raw = obs[:, 6].astype(float) * self.fb - self.reference
                fit = solve_pair(obs[:, 2:4], obs[:, 4:6], raw, K, relative)
                if fit is not None:
                    votes.append(fit[0])
        if votes:
            self.history.append((t, float(np.median(votes))))
        if len(self.history) < 4:
            return 0.
        delta = self.reference - np.median([v for _, v in self.history])
        # Heuristic response per pixel, with a 0.30 px dead band.
        return float(np.clip(np.sign(delta)*max(0., abs(delta)-.30)/8., -.10, .10))
