from turnfit import *
from tools.native_joint.motion_bias import integrate
from score import score
def rot(x,rv):
    p=x.copy()
    p[1:,1:4]=x[0,1:4]+np.cumsum(Rotation.from_rotvec(.5*(rv[1:]+rv[:-1])).apply(np.diff(x[:,1:4],axis=0)),axis=0)
    p[:,4:]=(Rotation.from_rotvec(rv)*Rotation.from_quat(x[:,4:])).as_quat()
    return p
def estimate(a,src='native',kmin=0.):
    y=a['y']; t=y[:,0]
    r=Rotation.from_quat(y[:,4:]);up=r.apply(a['acc'][np.maximum(0,a['stamps'].searchsorted(t)-1)]).mean(0);up/=np.linalg.norm(up)
    proj=r.inv().apply(up)
    rates=(r[:-1].inv()*r[1:]).as_rotvec()
    turns=np.sum(proj[:-1]*rates,axis=1)
    times=a['native'][a['edges'][24::10,0],0]
    data=np.array(list(series(a)))
    k=[];b=[];sdev=[]
    for j,(end,count) in enumerate(a['edges'][24::10]):
        if src=='native':
            sel=data[data[:,0]<=end]
            if not len(sel):continue
            val,scale,sigma=sel[-1,1:]
        else:
            p=a['pairs'][:count];axis=proj[:end].mean(0)
            val,scale,sigma=regression(np.c_[p[:,0],-p[:,1:]@axis])
        coeff=scale if abs(scale)>=kmin and abs(scale)>2*sigma else 0
        k.append((end,coeff))
        bias=fit_bias(a['pairs'][:count,0],a['pairs'][:count,1:])
        b.append((end,val+np.dot(proj[:end].mean(0),bias)))
    def sampled(lst):
        z=np.array([(0,0.)]+lst);return z[np.searchsorted(z[:,0],np.arange(len(t)-1),side='right')-1,1]
    return np.r_[0.,np.cumsum(turns*sampled(k))],np.r_[0.,np.cumsum(np.diff(t)*sampled(b))],up
def steer(a,ang,up):
    x=a['y']; p=a['p'].copy();mask=np.isfinite(a['at']);idx=x[:,0].searchsorted(a['at'][mask])
    y=rot(x,ang[:,None]*up)
    d=Rotation.from_rotvec(ang[idx,None]*up)
    p[mask,1:4]=y[idx,1:4]+d.apply(p[mask,1:4]-x[idx,1:4])
    p[mask,4:]=(d*Rotation.from_quat(p[mask,4:])).as_quat()
    return p,y
def test(n):
    a=case(n)
    for source in ('native','klt'):
        k,b,up=estimate(a,source)
        for tag,ang in [('ref',k*0),('gain',k),('half',k*.5),('bias',b),('both',k+b),('half_both',.5*(k+b))]:
            p,y=steer(a,ang,up)
            r,_=score(n,a,p,y)
            yield dict(ds=n,source=source,mode=tag,**r)
if __name__=='__main__':
    rows=[]
    for n in routes:
        r=list(test(n));rows.extend(r);print(n,*[round(x['ape'],4) for x in r],flush=True)
    with open('turn_pilot.csv','w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
