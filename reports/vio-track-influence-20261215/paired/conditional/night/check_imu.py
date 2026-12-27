"""Diagnostic consistency of reference poses with raw inertial samples on non-overlapping spans."""
from labels import d,write
from vertical import forward_rotation,unit
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def gravity(gt,stamps,rates,acc,span=10.):
    # Evaluate attitude at the IMU clock and compare to trapezoidal endpoint velocity.
    t=gt[:,0]; support=(t>=stamps[0])&(t<=stamps[-1])
    p=gt[support]; t=p[:,0];R=Rotation.from_quat(p[:,4:8])
    q=(stamps>=t[0])&(stamps<t[-1])
    ts=stamps[q];F=Slerp(t,R)(ts).apply(acc[q])
    G,_,_=forward_rotation(t,stamps,rates,acc)
    i=t.searchsorted(np.arange(t[0],t[-1]-.6,span))
    rows=[]
    for a,b in zip(i[:-1],i[1:]):
        ia,ib=t.searchsorted([t[a]+.5,t[b]+.5])
        t0,t1=(t[a]+t[ia])*.5,(t[b]+t[ib])*.5
        w0=(p[ia,1:4]-p[a,1:4])/(t[ia]-t[a])
        w1=(p[ib,1:4]-p[b,1:4])/(t[ib]-t[b])
        idx=(ts>=t0)&(ts<t1)
        h=ts[idx]
        g=np.sum(F[idx]*np.diff(np.r_[h,t1])[:,None],axis=0)/(t1-h[0])-(w1-w0)/(t1-t0)
        err=(R[a]*(G[a].inv()*G[b])*R[b].inv()).as_rotvec()
        rows.append(dict(start=t[a],end=t[b],gx=g[0],gy=g[1],gz=g[2],magnitude=np.linalg.norm(g),gyro_x_deg=np.degrees(err[0]),gyro_error_deg=np.degrees(np.linalg.norm(err))))
    return rows

def study(name):
    if name=='m3ed':
        imu=np.load(d/'m3ed-imu.npz')
        gt=np.load(d/'ref.npz')['gt']
        acc=np.load(d/'acc.npz')['m3ed']
    else:
        imu=np.load(d/(name+'.npz'));gt=imu['gt'];acc=imu['acc']
    rows=gravity(gt,imu['stamps'],imu['rates'],acc)
    y=unit(np.array([[q['gx'],q['gy'],q['gz']] for q in rows]))
    deg=np.degrees(np.arccos(np.clip(y[0]@y[-1],-1,1)))
    print(name,len(rows),'vertical discrepancy',round(deg,3))
    write(name+'-consistency.csv',rows)
if __name__=='__main__':study('m3ed')
