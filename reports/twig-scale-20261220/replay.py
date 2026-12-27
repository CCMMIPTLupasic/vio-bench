from pathlib import Path
import sys,csv,time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'twig-ablation-20261219'))
import experiment as e
from audit import independent
from scale_bias import SlowBias,Config,vw,with_prior
configs={'observer':None,'local03':Config(.03,0),'slow03':Config(.03,30),'slow10':Config(.10,30),'constant03':Config(.03,np.inf)}
def load(n):
    path=here.parent/'twig-imu-20261220'/'inputs'/(n+'.npz')
    if not path.exists():
        a=e.read(n)
        if n in e.routes[:6]:
            p,_,_=e.stream(a,'B0');e.validate(p,a['live'])
        return a
    with np.load(path) as z:return dict(z)
def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

def replay(a,cfg):
    orig=vw._node
    def remember(t,q,g,v,f,c,k):
        return with_prior(orig(t,q,g,v,f,c,k),c,k)
    with ExitStack() as stack:
        if cfg is not None:
            slow=SlowBias(cfg)
            stack.enter_context(patch.object(vw,'_node',remember))
            stack.enter_context(patch.object(vw,'_solve',slow.solve))
        p=e.window({k:a[k] for k in ('stamps','acc','native','at','head','post','gyro','cov','log')},'B0')
    trace=np.array(slow.trace) if cfg is not None else np.empty((0,10))
    return p,trace
def evaluate(n,tag,p,a,trace,*,perturbed=False):
    m,u=independent(a,p)
    sc=e.score(a,p)
    assert np.isfinite(p).all() and abs(u-sc['ape'])<1e-8 and m==sc['paired']
    if tag=='observer' and not perturbed:e.validate(p,a['live'])
    diag=dict(mean_bias='',median_bias='',mean_total='',clipped_pct='',median_sd='',info50='')
    if len(trace):
        keep=np.isfinite(trace[:,2])
        assert (trace[keep,2]<trace[keep,0]).all()
        diag.update(mean_bias=100*trace[:,4].mean(),median_bias=100*np.median(trace[:,4]),mean_total=100*trace[:,9].mean(),clipped_pct=100*np.mean(abs(trace[:,9])>.1),median_sd=100*np.median(trace[:,5]),info50=np.median(trace[:,6]))
    return dict(route=n,tag=tag,**sc,**diag)
def run(n):
    a=load(n);rows=[]
    for tag,cfg in configs.items():
        p,t=replay(a,cfg)
        r=evaluate(n,tag,p,a,t)
        if not rows:baseline=r
        for k in ('ape','along10','across10'):r['pct_'+k]=100*(r[k]/baseline[k]-1)
        rows.append(r);save(here/'runs'/(n+'.csv'),rows)
        np.savez_compressed(here/'runs'/(n+'-'+tag+'.npz'),p=p,trace=t)
        print(n,tag,round(r['ape'],5),round(r['pct_ape'],2),flush=True)
    return rows
if __name__=='__main__':
    (here/'runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(pool.map(run,e.routes),[])
    save(here/'results.csv',rows)
