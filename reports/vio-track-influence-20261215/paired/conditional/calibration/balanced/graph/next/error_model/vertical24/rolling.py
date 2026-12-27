"""Use observations already available to revise the metric increments inside the window.
The output at packet k stores the current endpoint. Old published rows never change.
"""
from joint_window import *
def history(a,o,c,nlag=12,check=False):
    t=o['t'];H,A,b=factors(a,o,c);valid=o['valid'];ends=t.searchsorted(t-c.span)
    out=np.zeros((len(t),nlag+1,7));bias=np.zeros((len(t),9))
    start=0
    for j in range(len(t)):
        if not valid[j]:start=j+1;continue
        i=max(start,ends[j])
        if j-i<2:continue
        path,bb=solve_window(H[i:j+1],A[i:j],b[i:j],c,check=check and (j%100==15),history=True)
        k=min(len(path),nlag+1)
        out[j,:k]=path[::-1][:k];bias[j]=bb
        # Older than the window: keep the last available estimate.
    valid_length=np.minimum(np.arange(len(t))-np.maximum.accumulate(np.where(valid,-1,np.arange(len(t))))-1,np.arange(len(t))-ends)
    for lag in range(1,nlag+1):
        m=np.flatnonzero(valid_length<lag)
        m=m[m>=lag]
        out[m,lag]=out[m-1,lag-1]
    assert np.isfinite(out).all()
    return out,bias
def revise(y,h,lag=2,fraction=1.,cap=.1,turn=1.,rot_lag=False,scale=1.,ratio=1.):
    # h[j,k] estimates the correction of interval j-k using data up to j.
    # The direct attitude of the current anchor only uses the current solution.
    s=np.clip(h[:,:lag+1,3],-cap,cap)*scale
    d=h[:,:lag+1,:3]
    D=d*np.minimum(1.,.02/np.maximum(np.linalg.norm(d,axis=2,keepdims=True),1.e-8))*turn
    base=np.vstack([np.zeros(3),np.repeat(D[:,0],2,axis=0)])
    z=rotate(y,base,1.+np.repeat(s[:,0],2))
    if lag==0:return z
    # Compute each new correction to previously integrated displacements. Apply
    # it to this anchor (both rows are released together) and all future anchors.
    first,second=np.diff(y[:,1:4],axis=0).reshape(-1,2,3).transpose(1,0,2)
    prevD=np.vstack([np.zeros(3),D[:-1,0]])
    def dist(j):
        if j==0 or not rot_lag:
            u=R.from_rotvec(.5*(D[:,0]+prevD)).apply(first)+R.from_rotvec(D[:,0]).apply(second)
            return u[:len(u)-j]*(1.+s[j:,j:j+1])
        q=D[j:,j]
        # Hold the previous packet's end rotation at its originally emitted value
        # for the first step boundary. Only change the current packet contribution.
        u=R.from_rotvec(.5*(q+prevD[:-j])).apply(first[:-j])+R.from_rotvec(q).apply(second[:-j])
        return u*(1.+s[j:,j:j+1])
    correction=np.zeros_like(first)
    last=dist(0)
    for j in range(1,lag+1):
        u=dist(j)
        correction[j:]+=(u-last[:-1])*fraction*ratio**(j-1)
        last=u
    z[1:,1:4]+=np.repeat(np.cumsum(correction,axis=0),2,axis=0)
    return z
def suite(a):
    rows=[]
    def add(tag,z):rows.append(evaluate(a,z,tag))
    y=combined(a,metric=None);o=observations(a,y)
    add('current',a['y']);add('tilt',y)
    for k,c in [('linear',Options()),('squared',Options(unc=2.)),('long',Options(unc=2.,span=6.)),('fixed',Options(prior='fixed'))]:
        h,bias=history(a,o,c,nlag=12,check=True)
        add(k,revise(y,h,lag=0))
        for lag in [1,2,4,8,12]:
            for rot in [False,True]:
                tag=f'{k}-{lag}'+('-r' if rot else '')
                add(tag,revise(y,h,lag=lag,rot_lag=rot))
    return rows
if __name__=='__main__':
    rows=[]
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            rows.extend(suite(load(n,v)))
            write('rolling.csv',rows)
            print(v,n,flush=True)
