"""Estimate a PSD two-channel variance model using disjoint calibration runs."""
from signals import *
from scipy.optimize import least_squares,nnls
import json
HORIZONS=[1,2,4,8,16,32,64,80,128,160,240,320]
TAUS=[.5,4.,32.]
def features(h,rate,period=.12):
    # For equal-length increments. D describes the variance of a difference,
    # hence twice the marginal variance of a single boundary error.
    L=[1./h,1./h**2,1.,rate**2]
    k=np.arange(1,h)
    for tau in TAUS:L.append((h+2*np.sum((h-k)*np.exp(-k*period/tau)))/h**2)
    return np.array(L)
def average(x,h):
    c=np.cumsum(x,axis=0)
    return (c[h-1:]-np.concatenate([np.zeros_like(c[:1]),c[:-h]],axis=0))/h
def get(n,main=False):
    a=data(n);z=dict(np.load(f'signals/{n}.npz'))
    if main:
        w=Replay(n,[421]);b=w.b
    else:
        f=dict(np.load('rebuild/'+n+'-base.npz'))
        b=poses(dict(a,pre=f['pre'],native=f['init'],gyro=f['gyro']),z['vis'],RobustTurn(rate_correction=gain()))[0]
    axis=axes(a,b)['comp'][:-1]
    U=R.from_quat(b[:,4:]);g=R.from_rotvec(np.nan_to_num(z['raw']))
    y=angle(U[:-1]*g*U[1:].inv(),axis)
    dt=z['dt'];turn=dot(np.nan_to_num(z['raw']),U[:-1].inv().apply(axis))
    lag=gain()*turn
    d=np.rad2deg(y+lag)/dt
    valid=z['ok']&np.isfinite(d)
    m=dict(dt=dt,rate=np.rad2deg(turn)/dt,u=axis,d=d,valid=valid,pose=b)
    if n in MOTION:
        gt=a['gt'];t=b[:,0]
        Q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
        frame=Q[:-1].inv()*Q[1:]
        error=np.rad2deg(angle(U[:-1]*g*frame.inv()*U[:-1].inv(),axis)+lag)/dt
        m['evaluation']=np.column_stack([error,error-d])
        m['mask']=valid&(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])
    return m
def moments(x,h):
    m=average(x['mask'][:,None].astype(float),h).ravel()>.999999
    e=average(x['evaluation'],h)[m]
    u=average(x['rate'],h)[m]
    return e,u
def calibrate(records):
    X=[];Y=[]
    for n in CAL:
        x=records[n]
        for h in HORIZONS:
            e,u=moments(x,h)
            if not len(e):continue
            for ids in np.array_split(np.argsort(abs(u)),3):
                if not len(ids):continue
                X.append(features(h,np.sqrt(np.mean(u[ids]**2))))
                Y.append(np.einsum('ij,ik->jk',e[ids],e[ids])/len(ids))
    X=np.array(X);Y=np.array(Y)
    # Equal contribution from each trajectory and scale after normalization
    # by the mean variance at that horizon. Matrices estimated jointly.
    D=np.array([Y[X[:,0]==v].mean(0)for v in X[:,0]])
    scale=np.sqrt(np.diagonal(D,axis1=1,axis2=2))
    denom=scale[:,:,None]*scale[:,None,:]
    params={}
    for name,I in [('white',[0]),('boundary',[0,1]),('bias',[0,2]),('drift',[0,1,2]),('gain',[0,1,2,3]),('memory',[0,1,2,3,4,5,6])]:
        x=X[:,I];sizes=np.sqrt(np.mean(x*x,axis=0))
        x=x/sizes;vals=[]
        for i in [0,1]:
            v=nnls(x/D[:,i,i,None],Y[:,i,i]/D[:,i,i])[0]
            vals.append(v)
        init=np.stack([np.sqrt(vals[0]+1e-10),np.zeros(len(I)),np.sqrt(vals[1]+1e-10)],axis=1)
        def cov(p):
            a,c,b=p.reshape(-1,3).T
            return np.stack([a*a,a*c,a*c,b*b+c*c],axis=1).reshape(-1,2,2)
        def residual(p):
            return ((np.einsum('ij,jkl->ikl',x,cov(p))-Y)/denom).ravel()
        sol=least_squares(residual,init.ravel(),max_nfev=1000)
        assert sol.success
        ret=np.zeros((7,2,2));ret[I]=cov(sol.x)/sizes[:,None,None]
        params[name]=ret
    return params
def assess(records,params):
    rows=[];examples=[]
    for label,z in records.items():
        n=label.split('-')[0]
        for h in HORIZONS:
            e,r=moments(z,h)
            if len(e)==0:continue
            for j,source in enumerate(['gyro','twig']):
                y=e[:,j]
                for tag,P in params.items():
                    base=features(h,0.)@P[:,j,j];V=base+r**2*P[3,j,j]
                    rows.append(dict(route=label,source=source,steps=h,model=tag,count=len(y),mean=y.mean(),rmse=np.mean(y*y)**.5,estimated=np.mean(V)**.5,
                        coverage=np.mean(abs(y)<1.96*np.sqrt(V)),nll=np.mean(.5*(np.log(2*np.pi*V)+y*y/V))))
        for j,source in enumerate(['gyro','twig']):
            x=z['evaluation'][z['mask'],j]
            y=z['evaluation'][z['mask'],1-j]
            examples.append(dict(route=label,source=source,mean=x.mean(),sigma=x.std(),corr=np.corrcoef(x,y)[0,1],lag1=np.corrcoef(x[1:],x[:-1])[0,1],
                               lag2=np.corrcoef(x[2:],x[:-2])[0,1],lag8=np.corrcoef(x[8:],x[:-8])[0,1]))
    save('temporal.csv',rows);save('correlation.csv',examples)
if __name__=='__main__':
    Path('angular').mkdir(exist_ok=True)
    records={}
    for n in MOTION+ALL:
        main=n in ALL and (n in records or n not in MOTION)
        label=n+('-main'if main else '')
        y=get(n,main)
        np.savez_compressed('angular/'+label+'.npz',**y)
        if 'evaluation'in y:records[label]=y
    pars=calibrate(records)
    Path('temporal.json').write_text(json.dumps({tag:a.tolist()for tag,a in pars.items()},indent=2))
    assess(records,pars)
    print(np.round(pars['memory'],8))
