from colored import infer
from trials import *
from scipy.stats import norm
def case(n):
    o,raw,c=data(n);v=load_obs(n)
    truth=v['truth']
    rows=[];example=[]
    for name in ['prior','joint','independent','plain','gauss','zero','fixed','ou','ar_joint']:
        m=infer(o,c,**json.load(open('memory.json'))) if name=='ar_joint' else estimate(o,c,name)
        e=m[:,0]-truth
        valid=np.isfinite(e)
        y=e[valid];sd=m[valid,1];q=norm.cdf(y/sd)
        row=dict(route=n,model=name,n=valid.sum(),rmse=np.mean(y*y)**.5,mae=abs(y).mean(),mean=y.mean(),p68=np.mean(abs(q-.5)<=.34),p95=np.mean(abs(q-.5)<=.475),
            nll=-np.mean(norm.logpdf(y,scale=sd)),offset=m[-1,4],bias=m[-1,2],k=m[-1,3],bias_sd=m[-1,6],gain_sd=m[-1,7])
        for h in (10,42,167):
            ok=np.convolve(valid.astype(int),np.ones(h),'valid')==h
            sums=np.convolve(e*o['dt'],np.ones(h),'valid')[ok]
            row['r'+str(h)]=np.mean(sums*sums)**.5;row['n'+str(h)]=len(sums)
        rows.append(row)
        if name in ('joint','prior'):
            for j in np.flatnonzero(valid):
                example.append(dict(route=n,model=name,idx=j,time=o['dt'][:j+1].sum(),err=e[j],sig=m[j,1],visual=o['z'][j]-truth[j],b=m[j,2],k=m[j,3],offset=m[j,4],p=m[j,8]))
    return rows,example
def aggregate():
    allrows,series=zip(*map(case,ROUTES[:4]))
    rows=sum(allrows,[]);save('angle_metrics.csv',rows);save('series_yaw.csv',sum(series,[]))
    pooled=[]
    for tag in dict.fromkeys(r['model']for r in rows):
        a=[r for r in rows if r['model']==tag]
        out=dict(model=tag,n=sum(r['n']for r in a))
        for k in ('rmse','mae','mean','p68','p95','nll','r10','r42','r167'):
            key='n'+k[1:] if k in ('r10','r42','r167') else 'n'
            p=2 if k in ('rmse','r10','r42','r167')else 1
            out[k]=np.average([r[k]**p for r in a],weights=[r[key]for r in a])**(1/p)
        pooled.append(out);print(tag,np.round(list(out.values())[2:],4))
    save('angle_summary.csv',pooled)
if __name__=='__main__':aggregate()
