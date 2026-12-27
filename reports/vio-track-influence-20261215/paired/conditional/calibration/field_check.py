"""Diagnostic using only retained samples. No estimation of TWIG poses or online tuning."""
import numpy as np,zipfile,io,sys,csv
from depth_compare import routes
from check_depth import read

def collect(ds,archive):
    zfile,tag,c=routes[ds]
    _,a,fb=read(zfile,tag)
    x,y,d,g,support,spread,lx,ly,ok,k,dt=a
    valid=(support>=5)&(spread<1.10)
    x,y,d,g,k=[v[valid].astype(float) for v in [x,y,d,g,k]]
    k=k.astype(int)
    with zipfile.ZipFile(archive) as f:
        b=np.loadtxt(io.BytesIO(f.read(f'c{c}/{ds}-singleMetricSix/offset.txt')))
    ix=np.searchsorted(b[:,0],k,side='right')-1
    est=np.where(ix>=0,b[ix,1],0.)
    # Same frame and one reference disparity bin, optionally the same vertical band.
    out=[]
    for band in [0,1]:
        groups=k*5000+np.minimum(199,np.floor(g*2)).astype(int)*10+band*(y//80)
        order=np.argsort(groups)
        rows=[]
        for ids in np.split(order,np.where(np.diff(groups[order]))[0]+1):
            if len(ids)<6:continue
            l=ids[x[ids]<250];r=ids[x[ids]>390]
            if min(len(l),len(r))<3:continue
            rows.append([k[ids[0]],np.median(g[r]-d[r])-np.median(g[l]-d[l])])
        if not rows:continue
        dates,v=np.asarray(rows).T
        a=np.array([[t,np.median(v[dates==t])] for t in np.unique(dates)])
        out.append(dict(ds=ds,band=band,matched=len(rows),frames=len(a),delta=np.median(a[:,1]),positive=np.mean(a[:,1]>0)))
    # Fit spatial terms using within-frame differences. Route-level holdout in evaluation.
    u=(x-319.5)/320.;v=(y-199.5)/200.
    X=np.c_[u,v,u*u,u*v,v*v,(g-5.)/5.]
    observed=g-d
    idx=np.split(np.arange(len(k)),np.where(np.diff(k))[0]+1)
    ids=[i for i in idx if len(i)>=10]
    # Subsample to avoid over-weighting a single frame with many lidar returns.
    rng=np.random.default_rng(42)
    fit=[]
    for i in ids:
        q=rng.choice(i,min(160,len(i)),replace=False)
        h=rng.permutation(q)
        fit.append(np.c_[X[q]-X[h],observed[q]-observed[h]])
    t=np.concatenate(fit)
    A=t[:,:-1];y=t[:,-1];w=np.ones(len(y))
    for _ in range(10):
        theta=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
        w=(1+((np.einsum('ij,j->i',A,theta)-y)/.3)**2)**(-.25)
    return dict(X=X,ids=ids,d=d,g=g,b=est,theta=theta,out=out)

def evaluate(ds,q,allsets):
    X,ids,d,g,b=[q[s] for s in ['X','ids','d','g','b']]
    donors=[k for k in allsets if k!=ds and k!='city']
    theta=np.median([allsets[key]['theta'] for key in donors],axis=0)
    curve=np.einsum('ij,j->i',X[:,:5],theta[:5])
    options={'scalar':b,'yaw':b*(1+(X[:,0]*320./528.73)**2),'x':b+X[:,0]*theta[0],'spatial':b+curve}
    rows=[]
    for name,p in options.items():
        err=abs(g/(d+p)-1.)*100
        delta=g-d-p
        scores=np.array([[np.median(err[i]),np.median(abs(delta[i])),np.median(abs(delta[i]-np.median(delta[i])))] for i in ids])
        rows.append(dict(ds=ds,model=name,n_frames=len(ids),medrel=np.median(scores[:,0]),medae=np.median(scores[:,1]),within_frame=np.median(scores[:,2]),slope_local=q['theta'][0],slope_donor=theta[0]))
    return rows

if __name__=='__main__':
    a={ds:collect(ds,sys.argv[1]) for ds in routes}
    for path,rows in [('lateral.csv',[r for v in a.values() for r in v['out']]),('field.csv',[r for ds,q in a.items() for r in evaluate(ds,q,a)])]:
        with open(path,'w') as stream:
            w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
