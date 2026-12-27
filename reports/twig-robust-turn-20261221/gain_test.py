"""Cross-fit the small signed prior and measure isolated raw gyro heading errors."""
from physical import *
from prior import CAL,value
from summary import read
def test(n):
    rows=[r for r in read('calibration') if r['route'] in CAL and r['route']!=n and int(r['steps'])==10]
    correction=1/(1+np.median([float(x['pct'])/100 for x in rows]))-1
    t,w,e=sample(load(n))
    # Reference orientation enters here only to define and score the vertical components.
    # This score sums signed step errors and ignores roll/pitch transport across the interval.
    out=[]
    for seconds in (2.,5.,10.,20.):
        k=round(seconds/np.median(np.diff(t)))
        total=lambda x:np.convolve(x,np.ones(k),'valid')*np.median(np.diff(t))
        u=total(w);a=total(e);b=a+(u+a)*correction
        turning=abs(u)>=seconds*5
        for tag,mask in [('all',np.ones(len(u),bool)),('turns',turning)]:
            if not mask.any():continue
            f=lambda x:np.sqrt(np.mean(x[mask]**2))
            out.append(dict(route=n,prior=correction,seconds=seconds,group=tag,count=int(mask.sum()),before=f(a),after=f(b),pct=100*(f(b)/f(a)-1)))
    return out
if __name__=='__main__':
    rows=sum(map(test,CAL+('m3ed','sand','ponds','city','spot_easy','spot_hard')),[])
    save('isolated.csv',rows)
    for r in rows:
        if r['group']=='turns' and r['seconds']==5:print(r['route'],r['count'],np.round([r[k] for k in ('before','after','pct')],4))
