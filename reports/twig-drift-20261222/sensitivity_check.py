"""Refit the entire model without each calibration log. Shift update schedule without refitting."""
from stress import policy
from phase import gen
from evidence import *
from scipy.stats import t as dist
def variant(omit):
    names=[n for n in CAL if n!=omit]
    ratios=[float(r['pct'])/100 for r in read(OLD/'calibration.csv')if r['route']in names and int(r['steps'])==10]
    assert len(ratios)==len(names)
    c=1./(1.+np.median(ratios))-1.
    v=calibrate(names,'far',c)
    d=matrix(names,'far',True)
    df,_,sd=dist.fit(d[3]/d[6],floc=0.)
    return v,dict(far=dict(sd=sd,df=df))
def sweep(n):
    w=Replay(n,[421]);rows=read('signals/'+n+'.csv')
    for omit,params in json.load(open('variants.json')).items():
        v,s=params
        p=probability(rows,s)
        z=np.array([change(r,'far',v,'mixture')for r in rows])
        w.evaluate('minus_'+omit,spin(w.b,rows,p*z))
    if n in FOUR:
        for i in range(8):
            x=gen((n,i));p,g,v=policy(x)
            w.evaluate('phase_'+str(i),spin(w.b,x,p*(g+v)))
    for r in w.results:r['pct']=100*(r['ape']/w.expected[421]-1)
    save('trace/'+n+'-sensitivity.csv',w.results);return w.results
if __name__=='__main__':
    json.dump({n:variant(n)for n in CAL},open('variants.json','w'),indent=2)
    with ProcessPoolExecutor(max_workers=2)as pool:save('sensitivity.csv',sum(pool.map(sweep,['sand','ponds','m3ed','city']+ALL[4:]),[]))
