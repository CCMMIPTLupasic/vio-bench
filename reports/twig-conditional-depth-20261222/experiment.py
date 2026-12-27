from common import *
from axes import Slerp
from graph import solve
from ape_metric import align,rms
def setup(n,window=9):
    a=load(n);g=a['gt'];K=a['K'];T=a['T'];clock=a['time']
    mask=(a['rho']>0)&(a['age']<=window)
    s,t=a['s'][mask],a['t'][mask]
    pairs,ix,count=np.unique(np.c_[s,t],axis=0,return_inverse=True,return_counts=True)
    ix=ix.ravel()
    enough=count>=3;keep=enough[ix]
    mask[mask]=keep
    i,j=pairs[enough].T
    ix=(np.cumsum(enough)-1)[ix[keep]]
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    nc,labels=connected_components(csr_matrix((np.ones(len(i)),(i,j)),shape=(len(clock),len(clock))),directed=False)
    subset=labels==np.bincount(labels).argmax()
    edges=subset[i]&subset[j]
    mask[mask]=edges[ix]
    ix=(np.cumsum(edges)-1)[ix[edges[ix]]]
    index=np.cumsum(subset)-1
    i,j=index[i[edges]],index[j[edges]]
    gyro=integrate(clock,a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    gyro=gyro[subset];clock=clock[subset]
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(clock)
    gt=np.column_stack([np.interp(clock,g[:,0],v)for v in g[:,1:4].T])+body.apply(T[:3,3])
    f=np.diag(K)[:2]
    def rays(v):return np.c_[(v-K[:2,2])/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]));y=rays(a['target'][mask])
    rho=a['rho'][mask]
    return a,mask,i,j,ix,gyro,clock,gt

import csv,os
from measure import reference
ROOT=Path(__file__).resolve().parent
def curve():
    with (ROOT/'curves.csv').open() as f: rows=list(csv.DictReader(f))
    return np.array([1.]+[np.nanmean([float(v['weight']) for v in rows if int(v['age'])==i]) for i in range(1,31)])

def prior(a):
    # The only predicted error available to the estimator is measured at t-1.
    K=a['K'];T=a['T'];s=a['s'];t=a['t'];ids=a['id']
    lookup=np.full((len(a['points']),32),-1,dtype=int)
    lookup[ids,a['age']]=np.arange(len(ids))
    prev=lookup[ids,a['age']-1];idx=prev.clip(0)
    assert np.all((prev<0)==(a['age']==1))
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    # Normal in previous image, independent of centre target at t.
    r=(rot[t-1].inv()*rot[s]).apply(rays(a['src']))
    b=r[:,:2]/np.maximum(.05,r[:,2:])*f+pp
    h=a['depth'][idx,:2]-b
    ok=(prev>=0)&(norm(h)>=1)&(r[:,2]>.05)
    normal=np.nan_to_num(h[:,::-1]*[1,-1]/np.maximum(norm(h)[:,None],1.e-10))
    signed=dot(normal,a['target'][idx]-b)
    # Transport previous normal via the incremental gyro rotation.
    inc=rot[t].inv()*rot[t-1]
    u=inc.apply(rays(a['target'][idx]))
    v=inc.apply(np.c_[normal/f,np.zeros(len(idx))])
    v=(v[:,:2]*u[:,2:]-u[:,:2]*v[:,2:])*f
    direction=v/np.maximum(1.e-12,norm(v)[:,None])
    ok&=(u[:,2]>.05)&(norm(v)>1.e-8)
    return np.where(ok,signed,0.),direction,ok

def share(a,mask,ix,w,fraction):
    # Reassign only to additional surviving depth-bearing observations on same edge.
    obs=a['obs'];P=a['points'];main=a['ix'][mask]
    nn=a['nn'][mask]
    pts=P[obs[nn,0].astype(int)]
    use=(nn>=0)&(pts[:,:,3]>0)&(pts[:,:,4]==0)
    count=use.sum(1)
    move=w*np.where(count>=5,fraction,0.)
    src,k=np.where(use&(move[:,None]>0))
    ref=nn[src,k]
    extra,fi,inv=np.unique(ref,return_index=True,return_inverse=True)
    b=np.bincount(inv.ravel(),weights=move[src]/count[src],minlength=len(extra))
    iw=np.r_[ix,ix[src[fi]]]
    out=np.r_[w-move,b]
    np.testing.assert_allclose(np.bincount(iw,weights=out),np.bincount(ix,weights=w),atol=1.e-10)
    return np.r_[main,extra],iw,out

def run(n,window=9):
    a,mask,i,j,ix,gyro,clock,gt=setup(n,window)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    sel=a['ix'][mask]
    age=a['age'][mask];w=curve()[age];one=np.ones(len(w))
    d,N,ok=[v[mask]for v in prior(a)]
    lag=1/(1+(d/2)**2)
    W=np.eye(2)[None]-(1-np.sqrt(lag))[:,None,None]*N[:,:,None]*N[:,None,:]
    rows=[]
    def evaluate(key,weights,whiten=None,offset=None,distribute=None):
        target,ind=sel,ix
        if distribute is not None:target,ind,weights=share(a,mask,ix,weights,distribute)
        obs=a['obs'][target];p=a['points'][obs[:,0].astype(int)]
        x=(gyro[j].inv()*gyro[i])[ind].apply(rays(p[:,1:3]))
        y=rays(obs[:,2:4] if offset is None else obs[:,2:4]-offset)
        q,it,step=solve(i,j,len(clock),ind,x,y,gyro,p[:,3],f,weights,whiten=whiten)
        delta=align(q,gt)-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        rows.append(dict(route=n,method=key,frames=len(clock),edges=len(i),N=len(ind),mass=weights.sum(),coverage=ok.mean(),
                     ref=norm(np.diff(gt,axis=0)).sum(),ape=rms(delta),rpe=rpe,it=it,step=step))
        print(n,key,len(clock),round(rows[-1]['ape'],6),it,flush=True)
    evaluate('klt',one)
    evaluate('age',w)
    evaluate('lag',w*lag)
    evaluate('normal',w,whiten=W)
    evaluate('shift',w,offset=d[:,None]*N)
    evaluate('handoff',w,distribute=1-lag)
    evaluate('half',w,distribute=.5)
    # Match the fraction per edge and erase its association with the particular track.
    nn=a['nn'][mask]
    pts=a['points'][a['obs'][nn,0].astype(int)]
    eligible=((nn>=0)&(pts[:,:,3]>0)&(pts[:,:,4]==0)).sum(1)>=5
    mean_move=np.bincount(ix,weights=eligible*(1-lag))/np.maximum(1,np.bincount(ix,weights=eligible))
    evaluate('matched',w,distribute=mean_move[ix])
    checks=[]
    for mode in ('slerp','bridge'):
        er=reference(a,mode)
        e=er(a['target'])[mask];v=a['target'].copy();v[mask]-=d[:,None]*N
        z=er(v)[mask]
        q=ok&np.isfinite(e+z)
        if q.any():
            checks.append(dict(route=n,mode=mode,N=q.sum(),mae=e[q].mean(),adjusted=z[q].mean(),better=np.mean(z[q]<e[q]),
                               bad=(e[q]>2).mean(),bad_adjusted=(z[q]>2).mean()))
    return rows,checks
if __name__=='__main__':
    rows=[];checks=[]
    for n in names:
        t,c=run(n);rows+=t;checks+=c
        save('results',rows);save('errors',checks)
