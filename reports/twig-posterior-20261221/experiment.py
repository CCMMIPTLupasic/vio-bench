from replay import *
from split import get_weights,solve
from native import metric_stereo as ms
from native.motion_scale import MotionScale
from reference import pairs,align,rms
from scipy.spatial.transform import Rotation
def load(n,seed=421):
    a=dict(np.load('data/'+n+'.npz'));g=np.load('stats/'+n+'.npy')
    f=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')
    return a,g,f['edges'],f['z']
def estimate(a,g,edges,span=10.):
    L=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    t=edges[1:]
    valid=(L>.05)&(abs(g[:,0])<.3)&(abs(g[:,1])<4)&(g[:,6]>=3)&(g[:,7]>=20)
    signals=np.zeros((len(L),8))
    for k,ti in enumerate(t):
        j=t.searchsorted(ti-span)
        x=g[j:k+1][valid[j:k+1]]
        if len(x)<4:continue
        s,c,se,ce,raw,h=x[:,:6].T
        beta=c/(1+s)
        def robust(values,err):
            med=np.median(values)
            noise=max(1.4826*np.median(abs(values-med)),np.median(err))/np.sqrt(len(values))
            return med,noise,np.sign(med)*max(0.,abs(med)-2*noise)
        m,r,b=robust(s,se)
        d,u,offset=robust(beta,ce/(1+s))
        _,_,fixed=robust(raw,np.zeros(len(raw)))
        q=-np.clip(np.median(h),0.,.4)*offset
        signals[k]=m,r,b,d,u,q,fixed,len(x)
    return signals
def variants(a,g,edges,z):
    y=estimate(a,g,edges)
    w=get_weights(edges,z);nom=np.ones_like(w)
    direct,disp,fixed=[np.clip(y[:,i],-.2,.2) for i in [2,5,6]]
    s=a['s']
    return {'strict':(s,nom),'split':(s,w),'common':(direct,nom),'both':(direct,w),
            'disp':(disp,nom),'fixed_depth':(fixed,nom),'off':(0*s,nom),
            'mean':(np.clip(y[:,0],-.2,.2),nom),'no_imu_gate':(direct,nom),
            'combine':(.5*(s+direct),nom)}
def run(a,edges,target,w,ungated=False):
    a=dict(a,s=target)
    with patch.object(ms,'supported',(lambda g,s,*args:s) if ungated else ms.supported):
        q=solve(a,edges,w)
    return publish(a,q)
def distances(ref,p,h=10):
    j,i=pairs(p[:,0],ref['gt'])
    gt=ref['gt'][i,1:4]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(ref['lever'])
    t=p[j,0]-p[j[0],0]
    k=t.searchsorted(t+h)
    s=np.flatnonzero(k<len(t));s=s[t[k[s]]-t[s]<h+.3]
    L=np.linalg.norm(gt[k[s]]-gt[s],axis=1)
    err=np.linalg.norm(x[k[s]]-x[s],axis=1)-L
    return err[L>.5]
def metrics(n,name,ref,p):
    r=score(ref,p);cnt,ape=independent(ref,p)
    assert r['paired']==cnt and abs(r['ape']-ape)<1e-6
    e=distances(ref,p)
    return dict(route=n,model=name,**r,pct=100*(ape/score(ref,ref['live'])['ape']-1),
                bias10=e.mean(),rmse10=np.sqrt(np.mean(e**2)))
def task(n):
    a,g,edges,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    out=[]
    for name,(s,w) in variants(a,g,edges,z).items():
        p=run(a,edges,s,w,name=='no_imu_gate')
        if name=='strict':validate(p,ref['live'])
        row=metrics(n,name,ref,p)
        np.savez_compressed('paths/'+n+'-'+name+'.npz',p=p,target=s)
        print(n,name,round(row['ape'],6),round(row['pct'],3),flush=True)
        out.append(row)
    return out
if __name__=='__main__':
    Path('paths').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(task,ROUTES),[])
    save('results.csv',out)
