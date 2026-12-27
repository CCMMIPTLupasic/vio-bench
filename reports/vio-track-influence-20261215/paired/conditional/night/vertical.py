"""Estimate vertical in gyro coordinates without assuming stationary periods."""
import numpy as np
from scipy.spatial.transform import Rotation

def norm(v):return np.linalg.norm(v,axis=-1,keepdims=True)
def unit(v):return v/np.maximum(1.e-10,norm(v))
def forward_rotation(t,stamps,rates,accel):
    """Piecewise constant IMU inputs, split exactly at camera times."""
    ok=t>=stamps[0]
    clock=t[ok]
    cuts=np.union1d(clock,stamps[(stamps>clock[0])&(stamps<clock[-1])])
    idx=stamps.searchsorted(cuts[:-1],side='right')-1
    assert np.min(idx)>=0 and np.max(cuts[1:]-stamps[idx])<.05
    dt=np.diff(cuts)
    inc=Rotation.from_rotvec(rates[idx]*dt[:,None]).as_matrix()
    W=np.empty((len(cuts),3,3));W[0]=np.eye(3)
    for k,m in enumerate(inc):W[k+1]=W[k]@m
    impulse=np.einsum('nij,nj->ni',W[:-1],accel[idx])*dt[:,None]
    I=np.vstack([np.zeros((1,3)),np.cumsum(impulse,axis=0)])
    k=np.maximum(cuts.searchsorted(t),0)
    return Rotation.from_matrix(W[k]),I[k],ok

def corrected_vertical(p,gyro,window=5.,speed_avg=.5,reference='initial',vx=True):
    t=p[:,0]
    # Position changes expressed in a common gyro frame. Earlier raw orientations
    # never change and contribute no gravity observations outside the window.
    R=Rotation.from_quat(p[:,4:8])
    G,I,ok=gyro
    F=G*R.inv()
    B=F[1:].apply(np.diff(p[:,1:4],axis=0))
    travel=np.r_[0,np.cumsum(norm(B).ravel())]
    X=np.vstack([np.zeros((1,3)),np.cumsum(B,axis=0)])
    b=np.maximum(0,np.minimum(np.arange(len(t))-1,np.searchsorted(t,t-speed_avg)))
    v=(X-X[b])/np.maximum(.001,t-t[b])[:,None]
    i=t.searchsorted(t-window)
    h=.5*(t+t[b])
    dt=h-h[i]
    Y=.5*(I+I[b])-(v if vx else 0)
    obs=(Y-Y[i])/np.maximum(.001,dt)[:,None]
    mag=norm(obs).ravel()
    mask=(b[i]>0)&ok[b[i]]&(dt>=window-.35)&(mag>6)&(mag<14)
    up=unit(obs)
    # Quaternion F takes output/world vectors to the gyro coordinate system.
    measured=F.inv().apply(up)
    count=np.cumsum(mask)
    if reference=='initial':
        k=np.minimum.accumulate(np.where(mask,np.arange(len(t)),len(t)))
        target=measured[k.clip(max=len(t)-1)]
    elif reference=='mean':
        target=unit(np.cumsum(mask[:,None]*measured,axis=0))
    else:raise ValueError('Unknown anchor')
    cross=np.cross(measured,target)
    rot=unit(cross)*np.arcsin(norm(cross).clip(max=1))
    speed=(travel-travel[i])/np.maximum(t-t[i],.001)
    return rot*mask[:,None],speed,mask,mag

def replace(p,rot,where='mid'):
    out=p.copy()
    R=Rotation.from_quat(p[:,4:])
    out[:,4:]=(Rotation.from_rotvec(rot)*R).as_quat()
    angle={'mid':(rot[:-1]+rot[1:])*.5,'start':rot[:-1],'end':rot[1:]}[where]
    step=Rotation.from_rotvec(angle).apply(np.diff(p[:,1:4],axis=0))
    out[1:,1:4]=p[0,1:4]+np.cumsum(step,axis=0)
    return out

def options(p,gyro,T):
    R=Rotation.from_quat(p[:,4:])
    G=gyro[0]
    raw=(R[0]*G*R.inv()).as_rotvec()
    axes=R.apply(T[:3,0])
    axis=axes*(raw*axes).sum(1,keepdims=True)
    yield 'rawgyro',raw
    yield 'pitch',axis
    for span in (2.,5.,10.):
        for anchor in ('initial','mean'):
            v,speed,ok,mag=corrected_vertical(p,gyro,span,reference=anchor)
            yield f'vert{int(span)}{anchor}',v
            if span==5:
                yield f'half{anchor}',v*.5
                yield f'fast{anchor}',v*(speed**4/(3.**4+speed**4))[:,None]
                yield f'pitch{anchor}',axes*(axes*v).sum(1,keepdims=True)
                yield f'bounded{anchor}',v*np.minimum(1,.05/np.maximum(1.e-9,norm(v)))
                yield f'rawforce{anchor}',corrected_vertical(p,gyro,span,reference=anchor,vx=False)[0]
