from posterior import *
from scipy.special import gammaln
from summary import read
def bank(a,g,t,rates=(0.,.0025,.005,.01,.02),nu=4.,floor=.01,prior=.05,step=.001,raw=False):
    x=np.arange(-round(.30/step),round(.30/step)+1)*step
    init=np.exp(-.5*(x/prior)**2);init/=init.sum()
    rates=np.array(rates)
    L=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    valid=(L>.05)&(abs(g[:,0])<.3)&(abs(g[:,1])<4)&(g[:,6]>=3)&(g[:,7]>=20)
    evidence=np.ones(len(rates))/len(rates)
    p=np.repeat(init[None,:],len(rates),axis=0)
    logs=[];out=[]
    for i,dt in enumerate(np.diff(t)):
        if dt>=1.:p[:]=init;evidence[:]=1./len(rates)
        elif i:
            for j,q in enumerate(rates):
                if q>0:p[j]=gaussian_filter1d(p[j],q*np.sqrt(dt)/step,mode='reflect')
        if valid[i]:
            sd=np.hypot(g[i,2],floor)
            z=(x-g[i,0])/sd
            if np.isfinite(nu):
                lp=gammaln(.5*(nu+1))-gammaln(.5*nu)-.5*np.log(nu*np.pi)-np.log(sd)-.5*(nu+1)*np.log1p(z*z/nu)
            else:lp=-.5*np.log(2*np.pi)-np.log(sd)-.5*z*z
            # Compute p(y_t | past) before updating the state or the drift weights.
            p*=np.exp(lp)[None,:]
            pred=p.sum(1)
            logs.append(np.log(np.r_[pred,evidence.dot(pred)]))
            p/=pred[:,None]
            evidence*=pred;evidence/=evidence.sum()
        s=a['s'][i]
        m=x if raw or s==0 else s+np.sign(s)*np.maximum(0.,np.sign(s)*(x-s))
        target=np.einsum('ij,j->i',p,m)
        out.append(np.r_[target,evidence.dot(target),evidence.dot(rates)])
    return np.array(out),np.array(logs)
def task(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'));w=get_weights(t,z)
    traj,log=bank(a,g,t)
    base=grid(a,g,t)
    np.testing.assert_allclose(traj[:,2],base[:,2],atol=1.e-10)
    np.savez_compressed('paths/'+n+'-bank.npz',traj=traj,log=log)
    opts={k:(traj[:,i],log[:,i]) for i,k in enumerate(['constant','half','normal','double','fast','auto'])}
    for k,kw in [('gauss',dict(nu=np.inf)),('no_floor',dict(floor=0.)),('double_floor',dict(floor=.02)),('broad',dict(prior=.10)),('narrow',dict(prior=.025))]:
        r,l=bank(a,g,t,rates=(.005,),**kw)
        opts[k]=(r[:,0],l[:,0])
    out=[]
    for tag,(target,predict) in opts.items():
        p=run(a,t,np.clip(target,-.20,.20),w)
        if tag=='normal':validate(p,np.load('paths/'+n+'-dynamic_mean.npz')['p'])
        out.append(dict(**metrics(n,tag,ref,p),log_score=predict.mean()))
    print(n,np.round([r['pct'] for r in out],2),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        save('sensitivity.csv',sum(pool.map(task,ROUTES),[]))
