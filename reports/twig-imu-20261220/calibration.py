"""Diagnostic of relative packet scale dispersion versus measured length error."""
from stress import *
from scipy.stats import spearmanr
def rho(x,y):
    return float(spearmanr(x,y)[0]) if len(x)>2 and np.ptp(x)>1e-10 and np.ptp(y)>1.e-10 else np.nan
def stats(pred,err):
    z=np.abs(err)/pred
    return dict(median_sigma_pct=100*np.median(pred),median_absolute_pct=100*np.median(abs(err)),rho=rho(pred,abs(err)),
                inside1=100*np.mean(z<=1),inside2=100*np.mean(z<=2),rms_z=np.sqrt(np.mean(z**2)),sat=100*np.mean(pred>=.12-1e-10))
def measure(n):
    if n in routes:
        with np.load(clean/(n+'.npz')) as z:a=dict(z)
    else:a=e.read(n)
    poses=a['pre'][::2]; gt=a['gt']
    t=poses[:,0]
    assert np.all(np.diff(gt[:,0])>0) and np.all(np.diff(t)>0)
    k=np.clip(np.searchsorted(gt[:,0],t),1,len(gt)-1)
    gap=gt[k,0]-gt[k-1,0]
    valid=(t>=gt[0,0])&(t<=gt[-1,0])
    truth=np.column_stack([np.interp(t,gt[:,0],g) for g in gt[:,1:4].T])
    body=poses[:,1:4]
    x=body+R.from_quat(poses[:,4:8]).apply(a['lever'])
    chord=e.norm(np.diff(body,axis=0))
    observed=e.norm(np.diff(x,axis=0)); target=e.norm(np.diff(truth,axis=0))
    have=np.isfinite(a['cov']).all(axis=(1,2))
    sig=np.array([np.sqrt(e.prior(c if ok else None,g[1])[3,3]) for c,g,ok in zip(a['cov'],a['log'],have)])
    raw=np.sqrt(a['cov'][:,9,9])/np.maximum(.3,a['log'][:,1])
    np.testing.assert_allclose(sig[have],.03*np.clip(raw[have]/.012,.5,2.)**2)
    q=valid[:-1]&valid[1:]&(np.maximum(gap[:-1],gap[1:])<=.25)&(chord>=.10)&(observed>=.10)
    pick=have&q
    err=(observed-target)/np.maximum(chord,1e-12)
    summary=[];samples=[];bins=[]
    for group,ok,pred in [('main',pick,sig),('raw',pick,raw),('fallback',q,sig),('tight',pick&(chord>=.15)&(np.maximum(gap[:-1],gap[1:])<=.225),sig)]:
        if ok.sum()<30:continue
        row=dict(route=n,group=group,total=len(sig),with_cov=have.sum(),used=ok.sum(),**stats(pred[ok],err[ok]))
        summary.append(row)
        if group!='main':continue
        for i in np.flatnonzero(ok):
            samples.append(dict(route=n,sec=t[i]-t[0],dt=t[i+1]-t[i],chord=chord[i],estimate=observed[i],truth=target[i],error_fraction=err[i],sigma=sig[i],raw=raw[i]))
        for l,h in [(0,.015),(.015,.03),(.03,.06),(.06,.12),(.12,1.)]:
            sel=pick&(sig>=l)&(sig<h)
            if sel.sum()>=10:bins.append(dict(route=n,lower=l,upper=h,used=sel.sum(),**stats(sig[sel],err[sel])))
    # Secondary route diagnostic. No Gaussian sum under an independence assumption.
    # Compare length error over disjoint approximate 2 s chords with the RMS scale indicator.
    intervals=[];i=0
    while i<len(t):
        j=t.searchsorted(t[i]+2.)
        if j>=len(t):break
        d=np.linalg.norm(body[j]-body[i])
        if (valid[i] and valid[j] and max(gap[i],gap[j])<=.8 and t[j]-t[i]<2.5 and d>=.3 and have[i:j].mean()>=.5):
            gtlen=np.linalg.norm(truth[j]-truth[i])
            err2=abs(np.linalg.norm(x[j]-x[i])-gtlen)/d
            intervals.append(dict(route=n,sec=t[i]-t[0],dt=t[j]-t[i],error=err2,indicator=np.sqrt(np.average(sig[i:j]**2,weights=chord[i:j]**2))))
        i=j
    print(n,[(r['used'],round(r['inside1'],2),round(r['inside2'],2),round(r['rho'],3)) for r in summary[:1]],'intervals',len(intervals))
    return summary,samples,bins,intervals
if __name__=='__main__':
    data=[measure(n) for n in e.routes]
    for f,group in zip(('calibration','packets','bins','intervals'),zip(*data)):
        write(here/(f+'.csv'),sum(group,[]))
    sec=[]
    for n,(_,_,_,rows) in zip(e.routes,data):
        x=np.array([r['indicator'] for r in rows]);y=np.array([r['error'] for r in rows])
        sec.append(dict(route=n,intervals=len(x),median_abs_pct=np.median(y)*100,rho=rho(x,y)))
    write(here/'two-second.csv',sec)
