from experiment_scale import *
from reference import pairs,align,rms
def average(q):return 100*np.expm1(np.mean(np.log(q)))
def factor(x,y):return np.sum(x*y)/np.sum(x*x)
def main():
    old=read(str(F/'metrics'));metrics=[];paths={}
    for n in GT+TEST:
        x0=np.load(F/'runs'/f'{n}-base.npz')['path'];g=obs(n)['gt']
        i,j=pairs(x0[:,0],g);g=g[j,1:4];y=g-g.mean(0)
        def aligned(x):
            np.testing.assert_array_equal(x[:,0],x0[:,0])
            return align(x[i,1:4],g)-g.mean(0)
        x=aligned(x0);paths[n]=x,y
        def add(kind,v,ape,h=None):
            assert abs(ape-rms(v-y))<1.e-6
            stretch=factor(x,v)
            rec=dict(route=n,model=kind,poses=len(x0),paired=len(x),ape=ape,stretch=stretch,ideal=factor(v,y),sim3=rms(v*factor(v,y)-y),matched=rms(x*stretch-y),delta=100*(ape/rms(x-y)-1),shift=np.nan,sigma=np.nan,updates=0)
            if h is not None:
                mask=(h[:,11]>0) if kind!="px_fixed" else (h[:,10]!=0)
                rec.update(shift=np.median(h[mask,10]),sigma=np.median(np.sqrt(h[mask,11])),updates=np.isfinite(h[:,13]).sum())
            metrics.append(rec)
        for k in ['base','common','avg20','positive','early20','constant']:
            r=next(v for v in old if v['route']==n and v['model']==k)
            v=x*float(r['stretch']) if k=='constant' else aligned(np.load(F/'runs'/f'{n}-{k}.npz')['path'])
            add(k,v,float(r['ape']))
        for file in sorted(Path('runs').glob(n+'-*.npz')):
            k=file.stem[len(n)+1:]
            r=read(str(file)[:-4])[0];a=np.load(file)
            add(k,aligned(a['path']),float(r['ape']),a['history'])
    for n in GT+TEST:
        x,y=paths[n]
        def lookup(k):return next(r for r in metrics if r['route']==n and r['model']==k)
        for k in ('state','px_full_noise','px_full_interval_affine','trained'):
            f=np.median([r['stretch'] for r in metrics if r['model']==k and r['route'] in GT and r['route']!=n]) if k!='trained' else 1.
            if k=='trained':
                train=[paths[m] for m in GT if m!=n]
                grid=np.arange(.80,1.301,.0001)
                objective=np.mean([np.log(np.sum(a*a)*grid**2-2*np.sum(a*b)*grid+np.sum(b*b))for a,b in train],axis=0)
                f=grid[np.argmin(objective)]
            ape=rms(x*f-y)
            metrics.append(dict(lookup('base'),model='fixed_'+k,ape=ape,stretch=f,ideal=factor(x*f,y),matched=ape,delta=100*(ape/rms(x-y)-1)))
    summary=[]
    for group,ns in [('all',GT+TEST),('initial',GT),('extra',TEST),('car4',cars),('spot',spot)]:
        def rr(k):return [r for r in metrics if r['model']==k and r['route'] in ns]
        for k in sorted(set(r['model']for r in metrics)):
            r=rr(k)
            assert len(r)==len(ns) and [t['route']for t in r]==ns
            ratio=col(r,'ape')/col(rr('base'),'ape')
            summary.append(dict(group=group,model=k,n=len(r),wins=(ratio<1-1.e-7).sum(),ape=average(ratio),median=100*(np.median(ratio)-1),worst=100*(max(ratio)-1),sim3=average(col(r,'sim3')/col(rr('base'),'sim3')),matched=average(col(r,'matched')/col(rr('base'),'ape')),vs_avg=average(col(r,'ape')/col(rr('avg20'),'ape')),vs_positive=average(col(r,'ape')/col(rr('positive'),'ape')),geomean_without_best=average(np.sort(ratio)[1:]),geomean_without_two=average(np.sort(ratio)[2:])))
    save('metrics',metrics);save('summary',summary)
if __name__=='__main__':main()
