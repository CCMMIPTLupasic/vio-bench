"""Sequential probability of the fitted angular discrepancy scale versus an unknown larger one."""
from blend import *
from scipy.stats import t as student_t
from numpy.polynomial.legendre import leggauss
nodes,weights=leggauss(64)
# log-uniform would be improper. Half-Cauchy conditional on scale >=1.
scales=np.tan(np.pi*(nodes+3)/8)
def calibrate_scale():
    records=sum([read('signals/'+n+'.csv')for n in CAL],[])
    result={}
    for k in ['diff','far']:
        y=[float(r[k])/float(r['dt'])for r in records if float(r['speed'])>=.5 and np.isfinite(float(r[k]))]
        df,_,sd=student_t.fit(y,floc=0.)
        result[k]=dict(df=df,sd=sd,count=len(y))
    return result
def probability(rows,ref,keys=('far',)):
    # Equal prior odds. The common scale parameter is marginalized with fixed quadrature nodes.
    log=np.log(weights*.5);posterior=[]
    for r in rows:
        for key in keys:
            x=float(r[key])/float(r['dt'])
            if float(r['speed'])<.5 or not np.isfinite(x):continue
            p=ref[key];q=(x/p['sd'])**2/p['df']
            log+=-np.log(scales)-.5*(p['df']+1)*(np.log1p(q/scales**2)-np.log1p(q))
        posterior.append(np.exp(-np.logaddexp(0.,logsumexp(log))))
    return np.array(posterior)
def alternatives(rows,fit,ref):
    v=np.array([change(r,'far',fit,'mixture')for r in rows])
    gyro=np.array([change(r,'far',fit,'gyro')for r in rows])
    p=probability(rows,ref);q=probability(rows,ref,('diff',))
    return dict(visual=v*p,discrepancy=v*q,both=v*probability(rows,ref,('diff','far')),control=gyro*p)
def experiment(n):
    w=Replay(n);rows=read('signals/'+n+'.csv')
    fit=json.load(open('fit.json'))['far'];ref=json.load(open('ref.json'))
    opts=alternatives(rows,fit,ref)
    for tag,d in opts.items():
        w.evaluate(tag,spin(w.b,rows,d))
        save('trace/'+n+'-evidence.csv',w.results)
    return w.results
if __name__=='__main__':
    ref=calibrate_scale()
    json.dump(ref,open('ref.json','w'),indent=2)
    print(ref,flush=True)
    for n in ALL:
        rows=read('signals/'+n+'.csv');print(n,[np.round(np.mean(probability(rows,ref,k)),4)for k in [('far',),('diff',),('diff','far')]],flush=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('evidence.csv',sum(pool.map(experiment,ALL[4:]+['sand','city','m3ed','ponds']),[]))
