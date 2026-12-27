"""Forward validation using non-overlapping elapsed-time slices."""
from models import *
from tools.native_joint.turn_gain import _fit

def metrics(y):
    d=np.degrees(y)
    return dict(n=len(d),mae=np.mean(abs(d)),rmse=np.sqrt(np.mean(d*d)),mean=np.mean(d),p90=np.percentile(abs(d),90))
def run():
    folds=[]; total=[]; details=[]; sensitivity=[]
    for n in routes:
        a=load(n,'main')
        duration=np.ptp(a['native'][:,0])
        for method,data in [('graph',graph(a)),('pnp',pnp(a,n))]:
            for kind in models:
                test=[]
                for i in [2,3,4]:
                    split=i*duration/5
                    train=data[data[:,1]<=split]
                    future=data[(data[:,0]>=split)&(data[:,1]<=(i+1)*duration/5+1.e-6)]
                    assert len(train)>=10 and len(future) and train[-1,1]<=future[0,0]
                    _,_,x,y=train.T
                    p=solve(x,y,kind)
                    if kind=='linear':np.testing.assert_allclose(p[1],_fit(x,y)[0],atol=1.e-10)
                    d=future[:,3]-predict(p,future[:,2],kind)
                    folds.append(dict(ds=n,source=method,model=kind,block=i+1,cut=split,n_train=len(x),b=p[0],k=p[1],q=p[2],**metrics(d)))
                    for (left,right,w,r),e in zip(future,d):
                        details.append(dict(ds=n,source=method,model=kind,block=i+1,t=right,w=w,r=r,error=e))
                    test.append(np.column_stack([future,d]))
                    if kind in ('signed','quad'):
                        for scale in [.003,.01,.03,.10,.30]:
                            alt=solve(x,y,kind,scale)
                            e=future[:,3]-predict(alt,future[:,2],kind)
                            sensitivity.append(dict(ds=n,source=method,block=i+1,model=kind,prior=scale,q=alt[2],**metrics(e)))
                u=np.vstack(test)
                for label,idx in [('all',np.ones(len(u),bool)),('positive',u[:,2]>np.deg2rad(3)),('negative',u[:,2]<-np.deg2rad(3)),('turn',abs(u[:,2])>np.deg2rad(3))]:
                    if not np.any(idx):continue
                    total.append(dict(ds=n,source=method,model=kind,group=label,**metrics(u[idx,4])))
            for label in ['all','turn']:
                print(n,method,label,*[round(r['mae'],5) for r in total if r['ds']==n and r['source']==method and r['group']==label])
    write('folds.csv',folds);write('future.csv',details);write('angles.csv',total);write('prior.csv',sensitivity)
if __name__=='__main__':run()
