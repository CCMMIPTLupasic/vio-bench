from coherent import *
from dataclasses import replace
def sweep(n):
    rows=[];a=load(n);cfg=Policy()
    for tag in ['minus','plus','tight','loose','early','late']:
        b=a;c=cfg
        if tag in ('minus','plus'):
            frac={'minus':-.05,'plus':.05}[tag]
            b=injected(a,frac)
            base=np.load(here/'stress'/(n+'-observer'+str(int(frac*100))+'.npz'))['p']
        else:
            c={'tight':replace(cfg,prior=.04),'loose':replace(cfg,prior=.06),'early':replace(cfg,short=2.7,long=5.4),'late':replace(cfg,short=3.3,long=6.6)}[tag]
            base=np.load(here/'runs'/(n+'-observer.npz'))['p']
        p,t=apply(b,c)
        r=evaluate(n,tag,p,a,t)
        r.update(response_pct='')
        if tag in ('minus','plus'):
            pos=p[:,1:4];clean=np.load(out/(n+'-agree.npz'))['p'][:,1:4]
            center=clean-clean.mean(0)
            gain=np.sum((pos-pos.mean(0))*center)/np.sum(center**2)
            r['response_pct']=100*(1-(gain-1.)/frac)
        ctrl=e.score(a,base)
        r.update(observer=ctrl['ape'],pct_ape=100*(r['ape']/ctrl['ape']-1))
        rows.append(r);np.savez_compressed(out/(n+'-'+tag+'.npz'),p=p,trace=t)
        print(n,tag,round(r['pct_ape'],2),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save(out/'stability.csv',sum(pool.map(sweep,e.routes),[]))
