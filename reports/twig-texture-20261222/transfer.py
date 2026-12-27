from grove import *
from scipy.optimize import minimize
from scipy.special import expit
routes=['m3ed','ponds','sand']
def signals(z):
    F=z['F'].astype(float);x=z['xy']
    ok=(F[:,2]==1)&(F[:,12]==1)
    wgap=norm(F[:,:2]-F[:,10:12])
    X=np.column_stack([np.log1p(F[:,8]*100),np.log1p(F[:,9]),np.log1p(norm(F[:,5:7]-x)),
          np.log(np.maximum(1e-10,F[:,16])),np.log(np.maximum(1e-10,F[:,15])),F[:,2]==0,F[:,12]==0,np.where(ok,np.log1p(wgap),0)])
    return X,wgap,ok
def fit(train,d):
    x=np.vstack([t[0][:,:d]for t in train])
    y=np.concatenate([t[1]for t in train])
    w=np.concatenate([np.full(len(t[1]),.5/len(t[1]))for t in train])
    m=x.mean(0);sd=x.std(0)
    x=np.column_stack([np.ones(len(y)),(x-m)/sd])
    def obj(b):
        p=np.einsum('ij,j->i',x,b)
        return np.sum(w*(np.logaddexp(0.,p)-p*y)),np.einsum('i,ij->j',w*(expit(p)-y),x)
    res=minimize(obj,np.zeros(d+1),method='BFGS',jac=True,options={'gtol':1e-7})
    assert res.success
    return np.r_[res.x[0]-np.sum(m*res.x[1:]/sd),res.x[1:]/sd]
def evaluate():
    out=[];counts=[];preds={}
    for mode in ('all','support'):
        data={}
        for n in routes:
            z=np.load('inputs/'+n+'.npz')
            X,gap,ok=signals(z)
            sel=z['mask'] if mode=='support' else np.ones(len(X),bool)
            y=abs(z['signed'])>1
            data[n]=X[sel],y[sel],z['frame'][sel]
            for group,use in [('all',sel),('consistent',sel&ok&(gap<=.5)),('conflict',sel&ok&(gap>1)),('incomplete',sel&~ok)]:
                counts.append(dict(route=n,mode=mode,group=group,N=use.sum(),bad=y[use].sum(),risk=y[use].mean()))
        for n,(x,y,frame) in data.items():
            for d,tag in [(3,'center'),(5,'texture'),(8,'windows')]:
                b=fit([data[k]for k in routes if k!=n],d)
                preds[n+'_'+mode+'_'+tag]=b
                p=b[0]+np.einsum('ij,j->i',x[:,:d],b[1:])
                loss=np.logaddexp(0.,p)-y*p
                if d==3:baseline=loss
                block=frame//50
                diff=np.bincount(block,weights=baseline-loss);N=np.bincount(block)
                ix=np.random.default_rng(42).integers(len(N),size=(3000,len(N)))
                lo,hi=np.percentile(diff[ix].sum(1)/N[ix].sum(1),[2.5,97.5])
                hits=0;budget=0
                for ids in np.split(np.arange(len(y)),np.flatnonzero(np.diff(frame))+1):
                    k=int(round(.1*len(ids)))
                    hits+=y[ids[np.argsort(-p[ids])[:k]]].sum();budget+=k
                out.append(dict(route=n,mode=mode,model=tag,N=len(y),auc=auc(y,p),logloss=loss.mean(),gain=(baseline-loss).mean(),lo=lo,hi=hi,hits=hits,budget=budget,recall=hits/y.sum()))
    save('transfer',out);save('gap',counts)
    np.savez('models',**preds)
if __name__=='__main__':evaluate()
