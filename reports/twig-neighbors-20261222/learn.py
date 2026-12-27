"""Leave one complete sequence out. Only forward labels supervise local quality."""
from evaluate import *
from diagnose import auc,grove
from scipy.special import expit
from scipy.optimize import minimize
from stencil import sample
forests=('m3ed','ponds','sand')
def predictors(r,z):
    from neighbors import dense
    # Fields available at runtime, with the same reverse KLT call for the center.
    h=dense(z)
    fb=np.linalg.norm(z[:,:2],axis=1)
    photo=np.where(np.isfinite(z[:,-1])&(z[:,-1]>=0)&(z[:,-1]<=255),z[:,-1],255)
    move=np.linalg.norm(r[:,2:4]-r[:,4:6],axis=1)
    center=np.column_stack([np.log1p(100*fb),np.log1p(photo),np.log1p(move)])
    pairs=h[:,3]
    present=np.isfinite(h[:,1])
    mismatch=np.log1p(np.nan_to_num(h[:,1],nan=0.)/.5)
    valid=z[:,11:15].sum(1)
    return np.column_stack([center,valid,pairs==1,pairs==0,mismatch])

def get(n):
    from features import features
    obs=np.load('inputs/'+n+'-obs.npz')
    r=np.split(obs['rows'],obs['cut'][:-1])
    m=np.load('measurements/'+n+'-stencil.npz')
    keys=m['keys'];cuts=m['cuts']
    rows=np.vstack([r[k//2]for k in keys])
    a=np.load('inputs/'+n+'-pixels.npz')['a']
    ix=np.flatnonzero(rows[:,1]==rows[:,0]+1)
    np.testing.assert_allclose(rows[ix,2:6],a[:,1:5],atol=.01,rtol=0.)
    ok=(a[:,11]>0)&(a[:,12]>0)&(a[:,6]<.5)
    X=predictors(rows,m['data'])
    assert np.isfinite(X).all()
    return dict(X=X,ids=ix[ok],bad=(abs(a[ok,9])>1).astype(float),frame=a[ok,0],keys=keys,cuts=cuts)

def fit(train,d):
    x=np.vstack([a['X'][a['ids'],:d]for a in train]).astype(float)
    y=np.concatenate([a['bad'] for a in train])
    mean=x.mean(0);sd=x.std(0)
    x=np.column_stack([np.ones(len(x)),(x-mean)/sd])
    w=np.concatenate([np.full(len(a['bad']),len(y)/len(train)/len(a['bad'])) for a in train])
    def obj(b):
        p=np.einsum('ij,j->i',x,b)
        loss=np.dot(w,np.logaddexp(0.,p)-p*y)+.5*np.sum(b[1:]**2)
        return loss,np.einsum('ij,i->j',x,w*(expit(p)-y))+np.r_[0.,b[1:]]
    sol=minimize(obj,np.zeros(d+1),method='L-BFGS-B',jac=True,options={'ftol':1.e-12})
    assert sol.success
    return np.r_[sol.x[0]-np.sum(mean*sol.x[1:]/sd),sol.x[1:]/sd]

def predict(x,b):
    return expit(b[0]+np.einsum('ij,j->i',x[:,:len(b)-1],b[1:]))

def stats(n,frame,y,ps):
    result=[];samples=[];cuts=np.r_[0,np.flatnonzero(np.diff(frame))+1,len(y)]
    for name,p in ps.items():
        rank=[];h=[]
        for i,j in zip(cuts[:-1],cuts[1:]):
            k=int(round(.1*(j-i)))
            if k:
                ids=i+np.argsort(-p[i:j],kind='stable')[:k]
                rank.extend(ids)
                h.append((int(frame[i]),int(y[ids].sum()),k))
        h=np.array(h)
        samples.append(h)
        hit=int(y[rank].sum())
        result.append(dict(route=n,model=name,n=len(y),bad=int(y.sum()),auc=auc(y.astype(bool),p),brier=np.mean((y-p)**2),
                           rejected=len(rank),hit=hit,precision=hit/len(rank),recall=hit/y.sum()))
    if n in forests:
        np.testing.assert_array_equal(samples[0][:,0],samples[-1][:,0])
        block=samples[0][:,0]//50
        change=np.bincount(block,samples[-1][:,1]-samples[0][:,1])
        rng=np.random.default_rng(42)
        delta=rng.choice(change,(5000,len(change))).sum(axis=1)/y.sum()
        print('diff vs center',n,np.round(100*np.percentile(delta,[2.5,50,97.5]),2))
        save(f'ct/{n}-blocks',[dict(block=i,delta=x) for i,x in enumerate(change)])
    return result

def run():
    data={n:get(n)for n in forests}
    out=[];models={}
    for n,a in data.items():
        ps={}
        for d,name in [(3,'center'),(6,'coverage'),(7,'neighbors')]:
            b=fit([data[z] for z in forests if z!=n],d)
            models[n+'-'+name]=b
            prob=predict(a['X'],b)
            ps[name]=prob[a['ids']]
            np.savez_compressed('measurements/'+n+'-'+name,keys=a['keys'],cuts=a['cuts'],p=prob.astype('float32'))
        out+=stats(n,a['frame'],a['bad'],ps)
    for n in ('Grove2','Grove3'):
        z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
        z=z[(z['scene']==n)&(z['accepted']==1)]
        a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
        rows=np.column_stack([z[k]for k in ('x','y','x','y','vx','vy')])
        x=predictors(rows,sample(a,b,rows))
        ps={k:np.mean([predict(x,models[r+'-'+k])for r in forests],axis=0)for k in ('center','coverage','neighbors')}
        out+=stats(n,np.zeros(len(z)),(z['epe']>1).astype(float),ps)
    np.savez('models',**models)
    save('heldout',out)
if __name__=='__main__':run()
