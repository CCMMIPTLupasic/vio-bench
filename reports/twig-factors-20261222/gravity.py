from engine import *
from ray_fit import unit
from scipy.spatial.transform import Slerp
from native.gravity_window import ForceIntegral
def axes(ref,b,span=6.5,chord=.5):
    """Mean transported specific force, raw and after subtracting visual acceleration."""
    t=b[:,0];s=ref['stamps'];F=ForceIntegral(s,ref['acc']);I=[];J=[]
    for ti,r in zip(t,R.from_quat(b[:,4:])):
        F.advance(ti,r);I.append(F.impulse.copy());J.append(F.second.copy())
    I,J=np.array(I),np.array(J)
    j=np.minimum(np.arange(len(t)),t.searchsorted(t-chord))
    l=t.searchsorted(t-span)
    V=(J-J[j]-b[:,1:4]+b[j,1:4])/np.maximum(.001,t-t[j])[:,None]
    u=unit(I-I[l]);u[0]=[0,-1,0]
    v=unit(V-V[l]);v[l==0]=u[l==0]
    return dict(raw=u,comp=v,life=unit(I))
def angle(q,u):
    a=q.as_quat()
    return (2*np.arctan2(np.sum(a[...,:3]*u,axis=-1),a[...,3])+np.pi)%(2*np.pi)-np.pi
def chain(x):
    out=[R.identity()]
    for q in R.from_rotvec(np.nan_to_num(x)):out.append(out[-1]*q)
    return R.concatenate(out)
def gain():
    here=os.getcwd();os.chdir(OLD)
    try:return value()
    finally:os.chdir(here)
