"""Diagnostic information in the local angular residual, with b, k and delay all unknown.
No GT. Rates in deg/s, additive offset in deg/s, multiplicative gain in %, time in ms.
"""
from signals import data,SPOT
import numpy as np
NEW=["easy2","sand2","road1","plaza"]
from signals import ALL,save
from clock_model import prefix,at
from scipy.spatial.transform import Rotation as R
def regression(X,y):
    # Local information at the last reweighting, with no external priors.
    w=np.ones(len(y))
    for _ in range(8):
        A=X*np.sqrt(w[:,None]);s=np.linalg.norm(A,axis=0)
        if np.any(s<1.e-10):return
        Z=A/s
        if np.linalg.cond(Z)>1.e6:return
        I=np.linalg.inv(Z.T@Z)
        p=I@(Z.T@(y*np.sqrt(w)))/s
        r=y-X@p
        scale=1.4826*np.median(np.abs(r-np.median(r)))
        w=1/(1+(r/max(2*scale,1.e-6))**2)
    fraction=1/I.diagonal()
    # Independent residual equivalent, not a confidence interval.
    spread=scale*np.sqrt(I.diagonal())/s
    return p,fraction,spread,scale
def one(n):
    a=data(n) if n not in NEW else dict(np.load(f'held/{n}-data.npz'))
    s=a['stamps'];w=a['rates'];t=a['t']
    vis=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    u=-a['T'][:3,1];dt=np.diff(t)
    ok=np.isfinite(vis).all(1)&(t[:-1]>=s[0])&(t[1:]<=s[-1])
    q=at(t,s,w,prefix(s,w));g=q[:-1].inv()*q[1:]
    iw=(s.searchsorted(t,'right')-1).clip(0,len(s)-1)
    omega=np.rad2deg(np.einsum('ij,j->i',g.as_rotvec(),u))/dt
    deriv=np.rad2deg(np.einsum('ij,j->i',g.apply(w[iw[1:]])-w[iw[:-1]],u))/dt
    assert np.all(np.isfinite(omega)) and np.all(np.isfinite(deriv))
    X=np.column_stack([np.ones(len(dt)),omega*.01,-deriv*.001])
    y=np.rad2deg(np.einsum('ij,j->i',(g*R.from_rotvec(np.nan_to_num(vis)).inv()).as_rotvec(),u))/dt
    rows=[]
    for seconds in (3.,9.6,30.):
        for start in np.arange(t[0],t[-1]-seconds+1.e-6,seconds/2):
            end=start+seconds
            mask=ok&(t[:-1]>=start-1.e-6)&(t[1:]<=end+1.e-6)
            if mask.sum()<9:continue
            val=regression(X[mask],y[mask])
            if val is None:continue
            p,info,sig,scale=val
            out=dict(route=n,seconds=seconds,start=start,count=mask.sum(),rate_mean=np.mean(omega[mask]),rate_std=np.std(omega[mask]),noise=scale)
            for i,key in enumerate(('offset','gain','time')):
                out[key]=p[i];out[key+'_info']=info[i];out[key+'_se']=sig[i]
            rows.append(out)
    return rows
if __name__=='__main__':
    y=regression(np.column_stack([np.ones(50),np.ones(50),np.arange(50)]),np.zeros(50));assert y is None
    x=np.column_stack([np.ones(80),np.sin(np.arange(80)),np.cos(np.arange(80))])
    coef=np.array([.01,.1,8.])
    np.testing.assert_allclose(regression(x,x@coef)[0],coef,atol=1.e-10)
    rows=sum(map(one,ALL+SPOT+NEW),[]);save('separability.csv',rows)
    summary=[]
    for n in ALL+SPOT+NEW:
        for seconds in (3.,9.6,30.):
            a=[r for r in rows if r['route']==n and r['seconds']==seconds]
            if not a:continue
            z=dict(route=n,seconds=seconds,windows=len(a))
            for key in ('offset','gain','time'):
                z[key+'_info']=np.median([r[key+'_info']for r in a])
                z[key+'_se']=np.median([r[key+'_se']for r in a])
                z[key+'_median']=np.median([r[key]for r in a])
                z[key+'_iqr']=np.ptp(np.percentile([r[key]for r in a],[25,75]))
            summary.append(z)
    save('separability_summary.csv',summary)
    for s in (3.,9.6,30.):
        d=[r for r in summary if r['seconds']==s]
        print(s,len(d),np.round([np.median([r[k]for r in d]) for k in ('offset_se','offset_iqr','gain_iqr','time_iqr','time_info')],4))
