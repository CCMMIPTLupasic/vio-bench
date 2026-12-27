import numpy as np
from scipy.spatial.transform import Rotation as R
from tools.native_joint.motion_bias import integrate
def pair_indices(a):
    t=a['native'][:,0]; xyz=a['native'][:,1:4]
    width=next(w for w in (10,8,6,4,2) if t[w]-t[0]<1.6)
    picked=[];ambiguous=0
    for end,total in a['edges']:
        i=np.arange(end-width,end,2)
        i=i[np.linalg.norm(xyz[i+2]-xyz[i],axis=1)/(t[i+2]-t[i])>.15]
        m=total-len(picked)
        assert 0<=m<=len(i)
        if not m:continue
        if m!=len(i):
            ambiguous+=1
            # One missing track-pair location is unknown. Use mean perturbation
            # over this block for all its remaining rows.
            picked.extend([i]*m)
        else:picked.extend([np.array([j]) for j in i])
    assert len(picked)==len(a['pairs'])
    return picked,ambiguous
def raw(a,ii):
    t=a['native'][:,0]
    start=np.min(ii)
    q=integrate(t[start:],a['stamps'],a['rates'])
    return q[ii+2-start].inv()*q[ii-start]
def residuals(a,b):
    ids,unknown=pair_indices(a)
    ii=np.concatenate(ids)
    delta=raw(a,ii)*raw(b,ii).inv()
    dt=a['native'][ii+2,0]-a['native'][ii,0]
    counts=np.array(list(map(len,ids)))
    old=np.repeat(a['pairs'][:,1:],counts,axis=0)
    update=(R.from_rotvec(old*dt[:,None])*delta).as_rotvec()/dt[:,None]-old
    b['pairs']=a['pairs'].copy()
    b['pairs'][:,1:]+=np.add.reduceat(update,np.r_[0,np.cumsum(counts)[:-1]],axis=0)/counts[:,None]
    return unknown
