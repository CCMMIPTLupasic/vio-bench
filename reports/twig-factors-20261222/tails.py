"""Out-of-route residual density check. Retrospective diagnostics, never fed to an estimator."""
from variance_model import *
from scipy.stats import norm,laplace,t as student
from scipy.special import gammaln

def channels(n):
    v=np.load('angular/'+n+'.npz');rate=v['rate'];valid=v['mask'];e=v['evaluation']
    base=n.split('-')[0]
    z=np.load('signals/'+base+'.npz')
    p=np.load('optical/'+base+'.npz')['pnp'][:,:3]
    x=R.from_rotvec(np.nan_to_num(z['raw']))*R.from_rotvec(np.nan_to_num(p)).inv()
    diff=np.rad2deg(angle(x,z['up']))/z['dt']
    diff[~np.isfinite(p).all(1)]=np.nan
    lag=-json.load(open('rotation.json'))['klt_time'][3]
    j=np.rad2deg(z['jitter'])/z['dt']
    return dict(gyro=e[valid,0],twig=e[valid,1],pnp=diff,pnp_corrected=diff+lag*j,
                klt=np.rad2deg(z['visdiff'])/z['dt'],paired=v['d'][valid])
def fit(x):
    y=x[np.isfinite(x)]
    nu,_,s=student.fit(y,floc=0.)
    return dict(normal=norm(0.,np.mean(y*y)**.5),laplace=laplace(0.,np.mean(abs(y))),student=student(nu,0,s))
def main():
    cal=[channels(n)for n in CAL]
    models={k:fit(np.concatenate([v[k]for v in cal]))for k in cal[0]}
    params=[]
    for tag,m in models.items():
        for label,law in m.items():
            params.append(dict(channel=tag,law=label,scale=law.args[-1],df=law.args[0] if label=='student'else None))
    save('densities.csv',params)
    rows=[]
    for n in FOUR+SPOT+[r+'-main'for r in FOUR]:
        for tag,x in channels(n).items():
            m=np.isfinite(x);y=x[m];d=m[1:]&m[:-1]
            for label,law in models[tag].items():
                q=law.ppf(.975)
                rows.append(dict(route=n,channel=tag,law=label,count=m.sum(),nll=-law.logpdf(y).mean(),mae=abs(y).mean(),
                                 rmse=np.mean(y*y)**.5,q95=q,coverage=np.mean(abs(y)<=q),p99=np.quantile(abs(y),.99),
                                 corr=np.corrcoef(x[:-1][d],x[1:][d])[0,1]))
    save('tail_check.csv',rows)
    for k in models:
        print(k,[(j,round(float(np.mean([r['nll'] for r in rows if r['route']in FOUR and r['channel']==k and r['law']==j])),4))for j in models[k]])
if __name__=='__main__':main()
