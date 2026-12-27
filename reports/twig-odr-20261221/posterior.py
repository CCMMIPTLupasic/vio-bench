"""Conditional models for incremental scale and a shared uncertain correction in a TWIG window."""
from scipy.special import ndtr,log_ndtr,expit
from scipy.ndimage import gaussian_filter1d
from supplement import *

def moments(s,y,se,slab=.05,prob=.5,shrink=1.,truncate=True):
    """Posterior moments of an excess over a conservative stereo estimate.
    Prior is an atom at zero and a Gaussian, restricted in the stereo direction when present.
    """
    ok=se>0.
    sd=np.where(ok,se*shrink,1.)
    direction=np.where(s<0.,-1.,1.)
    r=(y-s)*direction
    V=slab**2+sd**2
    m=r*slab**2/V
    a=sd*slab/np.sqrt(V)
    z=m/a
    logbf=np.log(sd/np.sqrt(V))+.5*(r/sd)**2*slab**2/V
    constrained=(s!=0.)&truncate
    logbf+=np.where(constrained,np.log(2.)+log_ndtr(z),0.)
    h=np.where(constrained,np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_ndtr(z)),0.)
    mu=m+a*h
    second=a*a+m*mu
    active=np.where(ok,expit(logbf+np.log(prob/(1.-prob))),0.)
    b=active*mu
    return np.clip(s+direction*b,-.20,.20),np.sqrt(np.maximum(0.,active*second-b*b)),active

def grid(a,g,t,drift=.005,prior=.05,nu=4.,floor=.01,step=.001,mode='bias'):
    """Gaussian random walk on relative scale or equivalent disparity.
    Robust packet likelihood. One update for each usable packet, no moving median.
    """
    edges=t[1:]
    length=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    valid=(length>.05)&(abs(g[:,0])<.3)&(abs(g[:,1])<4)&(g[:,6]>=3)&(g[:,7]>=20)
    x=np.arange(-round(.30/step),round(.30/step)+1)*step
    init=np.exp(-.5*(x/prior)**2);init/=init.sum()
    p=init.copy(); out=[]
    last=-np.inf
    for i,ti in enumerate(edges):
        dt=ti-t[i]
        if dt>=1.:p=init.copy();last=-np.inf
        elif i and drift:p=gaussian_filter1d(p,drift*np.sqrt(dt)/step,mode='reflect')
        if valid[i]:
            sd=np.hypot(g[i,2],floor)
            # Measurement noise scale includes grouped variation of fitted scale.
            p*=np.power(1+((x-g[i,0])/sd)**2/nu,-.5*(nu+1))
            p/=p.sum();last=ti
        mean=p.dot(x)
        dev=np.sqrt(max(0.,p.dot(x*x)-mean*mean))
        s=a['s'][i]
        direction=np.sign(s)
        mapped=x if s==0 else s+direction*np.maximum(direction*(x-s),0.)
        m=p.dot(mapped)
        u=np.sqrt(max(0.,p.dot(mapped**2)-m*m))
        out.append([mean,dev,m,u,ti-last])
    return np.array(out)

def alternatives(a,g,t):
    y=estimate(a,g,t)
    s=a['s']; old=extend(s,y[:,0])
    new,sd,prob=moments(s,y[:,0],y[:,1])
    sym,symsd,_=moments(s,y[:,0],y[:,1],truncate=False)
    m=grid(a,g,t)
    point=extend(s,m[:,0])
    rms=m[:,1]*((point!=s)|(s==0.))
    return dict(strict=(s,None),previous=(old,None),spike=(new,None),shared=(new,sd),
             symmetric=(sym,None),dynamic=(point,None),dynamic_joint=(point,rms),
             dynamic_mean=(np.clip(m[:,2],-.2,.2),None),dynamic_full=(np.clip(m[:,2],-.2,.2),m[:,3]))
native_solve=vw._solve
def joint_solution(nodes,pairs,means,delta):
    """Solve the joint normal equations with a rank-one correlated prior perturbation."""
    loc=native_solve(nodes,pairs,means)
    if not np.any(delta):return loc,0.,0.
    response=native_solve(nodes,pairs,means+delta)-loc
    col=np.stack([n.scale_column for n in nodes])
    score=delta.dot(np.einsum('ij,ij->i',col,loc[:,:4])-col[:,3]*means)
    curvature=delta.dot(delta*col[:,3]-np.einsum('ij,ij->i',col,response[:,:4]))
    assert curvature>=-1.e-7
    z=score/(1.+curvature)
    return loc+z*response,z,curvature

def window(a,t,w,target,sd=None,gate=None,logs=None):
    idx={v:i for i,v in enumerate(t[:-1]+.5*np.diff(t))}
    def posterior(nodes,pairs,means):
        if sd is None:return native_solve(nodes,pairs,means)
        ix=np.array([idx[u.time] for u in nodes])
        v=target[ix]
        scale=np.divide(means,v,out=np.zeros_like(v),where=abs(v)>1.e-12)
        out,z,k=joint_solution(nodes,pairs,np.asarray(means),sd[ix]*scale)
        if logs is not None:logs.append([ix[-1],means[-1],scale[-1],z,k])
        return out
    with patch.object(vw,'_solve',posterior),patch.object(ms,'supported',gate or ms.supported):
        return solve(dict(a,s=target),t,w)
def evaluate(n,ref,a,t,w,name,target,sd,gate=None):
    logs=[];start=time.perf_counter()
    p=publish(a,window(a,t,w,target,sd,gate,logs))
    ms_per_frame=1.e3*(time.perf_counter()-start)/len(a['poses'])
    if name=='strict':validate(p,ref['live'])
    row=metrics(n,name,ref,p)
    np.savez_compressed('paths/'+n+'-'+name+'.npz',p=p,target=target,sd=[] if sd is None else sd,logs=logs)
    print(n,name,round(row['ape'],5),round(row['pct'],3),flush=True)
    return dict(**row,ms=ms_per_frame)
def route(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    w=get_weights(t,z)
    return [evaluate(n,ref,a,t,w if name!='strict' else np.ones_like(w),name,*spec) for name,spec in alternatives(a,g,t).items()]
if __name__=='__main__':
    Path('paths').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(route,ROUTES),[])
    save('results.csv',out)
