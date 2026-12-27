"""Route-held-out conditional Student scales. No pose or GT in the predictors."""
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import minimize
from scipy.stats import t
from learn import get, forests, predictors, sample, cv2, auc, save
from concurrent.futures import ProcessPoolExecutor
FEATURES={'center':3,'count':6,'full':7}
AXES=('cross','along')
def read_route(n):
    z=get(n)
    a=np.load('inputs/'+n+'-pixels.npz')['a']
    v=a[(a[:,11]>0)&(a[:,12]>0)&(a[:,6]<.5)]
    np.testing.assert_array_equal(v[:,0],z['frame'])
    z['y']=v[:,9:11].astype(float)
    z['mask']={c:np.load(f'fits/{n}-{c}-mask.npy')[z['ids']] for c in (['twig','klt'] if n=='m3ed' else ['klt'])}
    return z

def nll(y,s,nu):
    return (.5*np.log(nu*np.pi)+gammaln(nu/2)-gammaln((nu+1)/2)+
            np.log(s)+.5*(nu+1)*np.log1p((y/s)**2/nu))

def objective(b,x,y,w):
    nu=np.exp(b[-1])
    log_s=np.einsum('ij,j->i',x,b[:-1])
    q=y*y*np.exp(-2*log_s)/nu
    frac=q/(1+q)
    loss=np.sum(w*nll(y,np.exp(log_s),nu))
    grad=np.einsum('ij,i->j',x,w*(1-(nu+1)*frac))
    dn=.5*np.sum(w*(1+nu*(digamma(nu/2)-digamma((nu+1)/2)+np.log1p(q))-(nu+1)*frac))
    return loss,np.r_[grad,dn]

def fit(train,d,axis):
    x=np.vstack([a['X'][a['ids'],:d]for a in train]).astype(float)
    y=np.concatenate([a['y'][:,axis]for a in train])
    mean=x.mean(0);sd=x.std(0)
    x=np.column_stack([np.ones(len(x)),(x-mean)/sd])
    w=np.concatenate([np.full(len(a['y']),1/len(train)/len(a['y']))for a in train])
    opt=minimize(objective,np.r_[np.log(np.median(abs(y))),np.zeros(d),np.log(3.)],args=(x,y,w),
                 method='L-BFGS-B',jac=True,options={'ftol':1.e-12,'gtol':1e-8},
                 bounds=[(None,None)]*(d+1)+[(np.log(.2),np.log(200.))])
    assert opt.success,opt.message
    slope=opt.x[1:-1]/sd
    return np.r_[opt.x[0]-np.sum(mean*slope),slope,np.exp(opt.x[-1])]

def predict(x,b):
    s=np.exp(b[0]+np.einsum('ij,j->i',x[:,:len(b)-2],b[1:-1]))
    assert np.isfinite(s).all() and (s>0).all()
    return s
def dist_stats(n,m,axis,group,y,s,nu,frame,base):
    loss=nll(y,s,nu)
    delta=base-loss
    block=frame.astype(int)//50
    tot=np.bincount(block,delta)
    cnt=np.bincount(block)
    idx=np.random.default_rng(42).integers(len(cnt),size=(3000,len(cnt)))
    est=tot[idx].sum(1)/np.maximum(cnt[idx].sum(1),1)
    lo,hi=np.percentile(est,[2.5,97.5])
    return dict(route=n,model=m,axis=axis,group=group,N=len(y),nu=nu,scale50=np.median(s),
                nll=loss.mean(),gain=delta.mean(),lo=lo,hi=hi,
                cov68=np.mean(abs(y/s)<=t.ppf(.84,nu)),cov95=np.mean(abs(y/s)<=t.ppf(.975,nu)),
                auc=auc(abs(y)>1,s))

def run(n):
    a=read_route(n)
    train=[read_route(k) for k in forests if k!=n]
    out=[];models={}
    groups=dict(all=np.ones(len(a['y']),bool),**a['mask'])
    for j,axis in enumerate(AXES):
        y=a['y'][:,j]
        for m,d in FEATURES.items():
            b=fit(train,d,j);nu=b[-1]
            models[m+'_'+axis]=b
            s=predict(a['X'][a['ids']],b)
            if m=='center':base=nll(y,s,nu)
            for g,sel in groups.items():
                out.append(dist_stats(n,m,axis,g,y[sel],s[sel],nu,a['frame'][sel],base[sel]))
            print(n,axis,m,'nu',round(nu,2),'nll',round(np.mean(nll(y,s,nu)),4),flush=True)
    np.savez('fits/'+n,**models)
    return out

def grove_transfer():
    out=[]
    z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    for scene in ('Grove2','Grove3'):
        v=z[(z['scene']==scene)&(z['accepted']==1)]
        images=[cv2.imread('inputs/'+scene+str(i)+'.png',0)for i in [0,1]]
        rows=np.column_stack([v[k]for k in ('x','y','x','y','vx','vy')])
        x=predictors(rows,sample(*images,rows))
        e=v['epe'];bad=e>1.
        for m in FEATURES:
            scales=[predict(x,np.load('fits/'+n+'.npz')[m+'_cross'])for n in forests]
            s=np.mean(scales,axis=0)
            k=round(.1*len(v))
            hit=bad[np.argsort(-s)[:k]].sum()
            out.append(dict(route=scene,model=m,N=len(v),bad=bad.sum(),k=k,hit=hit,recall=hit/bad.sum(),auc=auc(bad,s)))
    save('grove',out)

if __name__=='__main__':
    with ProcessPoolExecutor(2) as p:save('conditional',sum(p.map(run,forests),[]))
    grove_transfer()
