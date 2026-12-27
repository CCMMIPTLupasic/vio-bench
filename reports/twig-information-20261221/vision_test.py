"""Diagnostic propagation of image/depth residual uncertainty to the instantaneous visual yaw."""
from angles import setup,pairs,FB,fused
from correlations import *
from angular_cov import fit
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr
def pair_stats(k,D,K,T,C,t,obs,axis,fb):
    U,pts=pairs(k,D,T,t,obs)
    if U is None:return
    steps=[];vs=[];ds=[];counts=[]
    for i,(v,A) in enumerate(zip(pts,[U,U.T])):
        z=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,A)
        if z is None:return
        op,P,d,N=z
        est=R.from_rotvec(op)*R.from_matrix(A)
        # Forward camera motion is inverted in the body convention.
        jac=C.inv().apply(axis)
        if not i:jac=-est.apply(jac)
        vs.append(jac@P@jac)
        steps.append(C*(est if i else est.inv())*C.inv())
        ds.append(d);counts.append(N)
    gap=(steps[0]*steps[1].inv()).as_rotvec()@axis
    return fused(*steps),np.sqrt(np.mean(vs)),abs(gap),np.mean(ds),min(counts)
def run(n):
    D,K,T,C,t,obs=setup(n)
    o,gt=truth(n)
    inc=np.load('result/'+n+'-angles.npz')['base']
    rows=[]
    for i in np.flatnonzero(np.isfinite(gt+o['klt']+o['graph'])):
        u,sd,gap,dist,N=pair_stats(i,D,K,T,C,t,obs,o['axis'][i],FB[n])
        np.testing.assert_allclose(u.as_rotvec(),inc[i],atol=1.e-9)
        rows.append(dict(route=n,idx=i,std=np.rad2deg(sd/o['dt'][i]),reverse=np.rad2deg(gap/o['dt'][i]),reprojection=dist,inverse_count=1./N,
           disagreement=np.rad2deg(abs(o['klt'][i]-o['graph'][i])),klt=np.rad2deg(o['klt'][i]-gt[i]),graph=np.rad2deg(o['graph'][i]-gt[i])))
    print(n,len(rows),flush=True)
    return rows
def stats(rows):
    out=[]
    for n in ROUTES[:4]:
        data=[r for r in rows if r['route']==n]
        for tag in ('klt','graph'):
            y=np.array([float(r[tag]) for r in data])
            for signal in ('std','reverse','reprojection','inverse_count','disagreement'):
                x=np.array([float(r[signal]) for r in data])
                count=len(x)//4;order=x.argsort()
                rmse=lambda v:np.mean(v**2)**.5
                out.append(dict(route=n,model=tag,signal=signal,n=len(y),rank=spearmanr(x,abs(y)).statistic,low=rmse(y[order[:count]]),high=rmse(y[order[-count:]]),total=rmse(y),coverage=np.mean(abs(y)<=x) if signal=='std' and tag=='klt' else np.nan))
    save('vision_stats.csv',out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=sum(pool.map(run,ROUTES[:4]),[])
    save('vision.csv',data);stats(data)
