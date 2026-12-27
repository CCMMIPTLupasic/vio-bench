"""Estimate longitudinal residual scale from observable cues. Run from first/."""
from experiment import *
from measure import within
from bridge import bridge
from scipy.optimize import minimize
from scipy.stats import spearmanr, t as student
import json
def features(a):
    K=a['K'];T=a['T'];s=a['s'];t=a['t']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];pp=K[:2,2]
    ray=np.c_[(a['src']-pp)/f,np.ones(len(s))]
    x=(rot[t].inv()*rot[s]).apply(ray)
    base=x[:,:2]/np.maximum(.05,x[:,2:])*f+pp
    h=a['depth'][:,:2]-base
    mag=norm(h)
    ok=(mag>=1)&(x[:,2]>.05)&(a['rho']>0)
    u=np.where(ok[:,None],h/np.maximum(mag[:,None],1.e-10),0.)
    cross=dot(a['target']-base,u[:,::-1]*[1,-1])
    v=np.log1p(np.c_[a['age'],a['rho']*float(a['fxB']),mag,a['depth'][:,2:4],10*a['fb'],abs(cross)])
    return ok,u,cross,v

def truth(n,a,mode,axis=False):
    d=np.load('inputs/'+n+'_lidar.npz');D=d['patch'].astype(float)
    stable=((D>0).sum(1)>=5)&(D.max(1)<1.1*np.where(D>0,D,np.inf).min(1))
    rho=np.zeros(len(a['points']))
    rho[d['ids'][stable]]=np.nanmedian(np.where(D[stable]>0,D[stable],np.nan),axis=1)
    r=rho[a['id']]
    g=a['gt'];t=a['time'];T=a['T'];K=a['K'];s=a['s'];j=a['t']
    body=bridge(a,t) if mode=='bridge' else Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    x=(cam[j].inv()*cam[s]).apply(ray);motion=cam[j].inv().apply(p[s]-p[j])
    X=x+motion*r[:,None]
    proj=X[:,:2]/np.maximum(.1,X[:,2:])*np.diag(K)[:2]+K[:2,2]
    h=(motion[:,:2]*x[:,2:]-motion[:,2:]*x[:,:2])*np.diag(K)[:2]
    ok=(norm(motion)>.02)&(norm(h)>1.e-7)&(x[:,2]>.1)
    u=h/np.maximum(1.e-10,norm(h)[:,None])
    valid=ok&(r>.025)&(r<1)&(X[:,2]>.1)&(proj>=0).all(1)&(proj<[640,400]).all(1)
    if axis:return u
    return np.where(valid,dot(a['target']-proj,u),np.nan),r

def samples(n,mode):
    a,m,*_=setup(n)
    ok,u,c,v=features(a)
    y,r=truth(n,a,mode)
    sel=ok&m&np.isfinite(y)
    return v[sel],y[sel],c[sel],a['id'][sel],(100*a['s']+a['t'])[sel]

def fit(data,held,k):
    train=[n for n in data if n!=held]
    v=np.vstack([data[n][0][:,:k] for n in train])
    y=np.concatenate([data[n][1] for n in train])
    w=np.concatenate([np.full(len(data[n][1]),1/len(data[n][1])/len(train)) for n in train])
    mu=w@v;std=np.sqrt(w@(v-mu)**2)
    X=np.c_[np.ones(len(v)),(v-mu)/std]
    def objective(b):
        l=np.einsum("ij,j->i",X,b);z=y**2*np.exp(-2*l)/3
        return np.sum(w*(l+2*np.log1p(z)))+.005*np.sum(b[1:]**2),np.einsum("ij,i->j",X,w*(1-4*z/(1+z)))+.01*np.r_[0,b[1:]]
    res=minimize(objective,np.zeros(k+1),jac=True,method='BFGS')
    assert res.success,res
    return dict(train=train,b=res.x.tolist(),mu=mu.tolist(),std=std.tolist())
def predict(v,model):
    b=model['b']
    return np.exp(b[0]+np.einsum('ij,j->i',(v[:,:len(b)-1]-model['mu'])/model['std'],b[1:]))
def assess():
    scores=[];bins=[];models={}
    for mode in ('slerp','bridge'):
        data={n:samples(n,mode) for n in names}
        for n,(v,y,c,ids,pair) in data.items():
            mods=[fit(data,n,k) for k in (6,7)]
            if mode=='slerp':models[n]=mods
            base,full=[predict(v,m) for m in mods]
            bad=abs(y)>2
            nll=lambda s:-student.logpdf(y,3,scale=s)
            delta=nll(base)-nll(full)
            unique,idx,cnt=np.unique(ids,return_inverse=True,return_counts=True)
            auc=lambda s:within(pair,s,bad)
            scores.append(dict(mode=mode,route=n,N=len(y),tracks=len(unique),bad=bad.mean(),
                signed=spearmanr(c,y).statistic,magnitude=spearmanr(abs(c),abs(y)).statistic,
                geo_auc=auc(base),full_auc=auc(full),geo_nll=nll(base).mean(),full_nll=nll(full).mean(),
                gain=delta.mean(),pertrack=(np.bincount(idx,weights=delta)/cnt).mean(),coef=mods[1]['b'][-1]/mods[1]['std'][-1]))
            for low,high in [(0,.5),(.5,1),(1,2),(2,np.inf)]:
                q=(abs(c)>=low)&(abs(c)<high)
                if q.any():bins.append(dict(mode=mode,route=n,lo=low,hi=high,N=q.sum(),bad=bad[q].sum(),med=np.median(abs(y[q])),sign=np.mean(np.sign(y[q])==np.sign(c[q]))))
            print(n,mode,len(y),len(unique),*[round(scores[-1][k],4) for k in ('signed','magnitude','geo_auc','full_auc','gain','pertrack','coef')])
    save('scores',scores);save('bins',bins)
    Path('models.json').write_text(json.dumps(models,indent=2))
if __name__=='__main__':assess()
