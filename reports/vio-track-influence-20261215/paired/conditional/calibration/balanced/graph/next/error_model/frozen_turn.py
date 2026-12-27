"""Estimate rates before the main Rosario turn. Hold the model fixed thereafter."""
from angular import *
from confirm import pnpdata,fit
from run_stream import replay
from score import score,delta
def test():
    n='rosario'
    for mode in ('main','wide'):
        a=load(n,mode)
        for tag in ['ray','turn','checked']:
            p,y,h=replay(a,'balanced-turn-check' if tag=='checked' else 'balanced-turn',turn=tag!='ray',freeze=100.)
            q,_=score(n,a,p,y)
            j,i=pairs(p[:,0],a['gt'])
            t=p[j,0]-p[0,0]
            x=p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(a['lever'])
            xgt=a['gt'][i,1:4]
            for left in [(120,140),(125,140),(130,140),(115,140)]:
                for right in [(180,187),(181,187),(180,186)]:
                    result=dict(mode=mode,method=tag,start1=left[0],end1=left[1],start2=right[0],end2=right[1],
                        k=h[-1,-1] if len(h) else 0.,angle=direction(None,x,t,left,right),gt=direction(None,xgt,t,left,right),ape=q['ape'],end=q['end'])
                    yield result
def predict():
    a=load('rosario','main')
    _,t,g,v=map(np.asarray,zip(*segments(a)))
    data=pnpdata('rosario')
    for split in [70,100,120,140]:
        for tag,x in [('graph',np.c_[t,g[:,1],v[:,1]]),('pnp',data)]:
            train=x[x[:,0]<split]
            test=x[(x[:,0]>=140)&(x[:,0]<180)]
            k=fit(train[:,1],train[:,2]-train[:,1])[0]
            for label,slope in [('bias',0.),('linear',k)]:
                b=np.median(train[:,2]-(1+slope)*train[:,1])
                resid=test[:,2]-test[:,1]*(1+slope)-b
                yield dict(split=split,source=tag,model=label,n=len(test),ntrain=len(train),k=slope,b=b,mae=np.rad2deg(np.mean(abs(resid))),rms=np.rad2deg(np.mean(resid**2)**.5))
if __name__=='__main__':
    rows=list(test());save('hold.csv',rows)
    for r in rows[::12]:print(r)
    rows=list(predict());save('predict.csv',rows)
    for r in rows:
        if r['split']==100:print(r)
