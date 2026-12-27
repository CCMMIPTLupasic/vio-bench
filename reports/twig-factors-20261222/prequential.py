"""Chronological conditional evidence for real clock variation. Diagnostic, no GT.
Positive scores prefer a random walk to a constant delay. Compare on future pairs.
"""
from clock_paths import *
from scipy.special import logsumexp
from scipy.stats import spearmanr
from reproduce import *
from signals import ALL,save
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from rig.turn_check import _rotation
from clock_model import prefix,at
import cv2
cv2.setNumThreads(1)
def evidence(t,s,w,p):
    err,ok=residuals(t,s,w,p)
    weights=np.ones((len(WALKS),len(GRID),len(SD)))
    weights/=weights.sum((1,2),keepdims=True)
    records=[];contrib=[]
    for i,dt in enumerate(np.diff(t)):
        mean=np.einsum('ijk,j->i',weights,GRID)
        records.append(mean)
        if ok[i]:
            log=-3*np.log(SD)-3*np.log1p((err[i,:,None]/SD)**2/3.)
            weights*=np.exp(log-log.max())[None,:,:]
            mass=weights.sum((1,2))
            weights/=mass[:,None,None]
            contrib.append(np.log(mass)+log.max())
        else:contrib.append(np.zeros(len(weights)))
        q=.5*dt*WALKS**2
        assert q.max()<=.5
        flux=(weights[:,1:,:]-weights[:,:-1,:])*q[:,None,None]
        weights[:,:-1]+=flux;weights[:,1:]-=flux
    scores=np.array(contrib)
    ref,z=posterior(t,s,w,p)
    np.testing.assert_allclose(scores.sum(0),z)
    np.testing.assert_allclose(ref[:,[0,1]],np.array(records)[:,[0,2]])
    return scores,np.array(records),ok
def boot(t,scores,valid,seed):
    # Reweight contiguous 5-second blocks of precomputed predictive scores.
    group=((t-t[0])/5.).astype(int)
    n=np.bincount(group,weights=valid)
    w=np.bincount(group,weights=np.where(valid,scores,0))
    k=n>0;n=n[k];w=w[k]
    z=np.random.default_rng(seed).integers(len(w),size=(3000,len(w)))
    stat=w[z].sum(1)/n[z].sum(1)
    return w.sum()/n.sum(),*np.percentile(stat,[2.5,97.5])
def rot(t,s,w,ms):
    q=at(t[:-1]+ms*.001,s,w,prefix(s,w));r=at(t[1:]+ms*.001,s,w,prefix(s,w))
    return q.inv()*r
def directions(a):
    rows=np.split(a['rows'].astype(float),a['cut'][:-1])
    C=R.from_matrix(a['T'][:3,:3])
    out=[]
    cv2.setRNGSeed(0)
    for i in range(len(a['t'])-1):
        m=i%2;block=rows[i//2];v=[]
        for j,k in ((m,m+1),(m+1,m)):
            g=_rotation(block[(block[:,0]==j)&(block[:,1]==k)],a['K'])
            v.append((C*(g.inv()if j<k else g)*C.inv()).as_rotvec() if g is not None else np.full(3,np.nan))
        out.append(v)
    return np.array(out)
def evaluate(n,idx):
    a=observations(n) if n!='sand2'else dict(np.load('held/sand2-data.npz'))
    t=a['t'];s=a['stamps'];w=a['rates']
    p=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    side=directions(a)
    out=[]
    for j,key in enumerate(('mean','forward','reverse')):
        v=p if not j else side[:,j-1,:]
        scores,means,ok=evidence(t,s,w,v)
        mask=ok&(t[:-1]>=t[0]+10)
        before=mask&(t[:-1]<.5*(t[0]+t[-1]))
        after=mask&~before
        base=rot(t,s,w,means[:,0])
        walk=rot(t,s,w,means[:,2])
        obs=R.from_rotvec(np.nan_to_num(v))
        e=(base*obs.inv()).as_rotvec()
        ew=(walk*obs.inv()).as_rotvec()
        def lag1(y):
            z=y[mask]-y[mask].mean(0)
            use=mask[1:]&mask[:-1];mu=y[mask].mean(0)
            return ((y[1:][use]-mu)*(y[:-1][use]-mu)).sum()/(z*z).sum()
        # Independent estimates in each half, on the same kind of observation.
        l=len(t)//2
        half=delay(t[l:],s,w,v[l:])[-1,0]*1.e3
        early=means[l,0]
        for k,q in enumerate(WALKS[1:],1):
            avg,lo,hi=boot(t[:-1],scores[:,k]-scores[:,0],mask,20261222+idx)
            out.append(dict(route=n,source=key,rate=q,count=mask.sum(),gain=avg,lo=lo,hi=hi,early_ms=early,late_ms=half,change_ms=half-early,
                          full_ms=means[-1,0],walk_ms=means[-1,2],rho_base=lag1(e),rho_walk=lag1(ew),median_deg=np.rad2deg(np.median(np.linalg.norm(e[mask],axis=1))),
                          median_walk_deg=np.rad2deg(np.median(np.linalg.norm(ew[mask],axis=1)))))
        if key=='mean':
            np.savez_compressed('predictive/'+n+'.npz',t=t[:-1]-t[0],means=means,scores=scores,mask=mask,res=e,walk=ew)
        print(n,key,np.round([early,half,out[-2]['gain'],out[-2]['lo'],out[-2]['hi'],out[-2]['rho_base']],4),flush=True)
    return out
if __name__=='__main__':
    Path('predictive').mkdir(exist_ok=True)
    save('prequential.csv',sum([evaluate(n,i)for i,n in enumerate(ALL+SPOT+NEW)],[]))
