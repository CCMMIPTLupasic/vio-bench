"""Generate signed rate differences in rad/s in the local vertical direction."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from replay import ROUTES,save
from native.gravity_window import ForceIntegral
def observations(raw,pre,native,gyro,stamps,acc,inc,epi):
    t=pre[:,0]
    dt=np.diff(t)
    rc=R.from_quat(pre[:,4:])
    force=ForceIntegral(stamps,acc)
    axis=[]
    for ti,r in zip(t[:-1],rc[:-1]):
        force.advance(ti,r)
        axis.append(r.inv().apply(force.impulse/max(np.linalg.norm(force.impulse),1.e-10)))
    axis=np.array(axis)
    ok=np.isfinite(raw).all(1)&(np.linalg.norm(axis,axis=1)>.9)&(dt<1.)&(gyro[1:,4]>0)&(gyro[:-1,4]>0)
    def project(x):
        return np.einsum('ij,ij->i',x,axis)/dt
    def difference(x):
        good=np.isfinite(x).all(1)&ok
        res=np.full(len(dt),np.nan)
        delta=R.from_rotvec(x[good])*R.from_rotvec(raw[good]).inv()
        res[good]=np.sum(delta.as_rotvec()*axis[good],1)/dt[good]
        return res
    def step(v):
        return (v[:-1].inv()*v[1:]).as_rotvec()
    graph=step(R.from_quat(native[:len(t),4:]))
    return dict(t=t,dt=dt,omega=np.where(ok,project(raw),np.nan),graph=difference(graph),
           klt=difference(inc),epi=difference(epi),pre=difference(step(rc)),old=difference(step(R.from_quat(gyro[:,:4]))),axis=axis)
def make(n):
    a=dict(np.load('inputs/'+n+'-ref.npz'));b=np.load('result/'+n+'-epi.npz')
    r=observations(b['gyro'],a['pre'],a['native'],a['gyro'],a['stamps'],a['acc'],np.load('result/'+n+'-angles.npz')['base'],b['epi'])
    np.savez_compressed('result/'+n+'-measurement.npz',**r)
    return r
if __name__=='__main__':
    for n in ROUTES:
        obs=make(n)
        print(n,'available steps, median, MAD (deg/s), slope (%)')
        for k in ['graph','klt','epi','pre','old']:
            ok=np.isfinite(obs[k]);w=obs['omega'][ok];z=obs[k][ok]
            if not len(w):continue
            print(k,len(w),np.round([np.rad2deg(np.median(z)),np.rad2deg(np.median(abs(z-np.median(z)))),100*np.polyfit(w,z,1)[0]],4))
