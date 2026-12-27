from gravity import *
from reset import reset
from joint_window import Window,Spec
from time import perf_counter
CORE={'dense':Spec(),'triangle':Spec('corr'),'diag':Spec('diag'),'physical':Spec('physical'),'endpoint':Spec(endpoint=1.),'side':Spec(nhc=True),'all':Spec('physical',1.,True)}
def solve(w,tag,spec,axis,poses=None,target=None):
    if poses is None:poses=w.b
    if target is None:target=w.targets['base']
    paths={}
    for seed,wt in w.w.items():
        window=Window(w.t,wt,poses,axis,w.T[:3,2],spec)
        with window.install():
            paths[seed]=run(dict(w.a,poses=poses),w.t,target,wt)
        if tag=='dense':
            diff=np.max(abs(paths[seed]-w.paths['base'][seed]))
            assert diff<1.e-7,diff
        if not np.isfinite(paths[seed]).all():raise ValueError((w.n,tag))
    w.evaluate(tag,paths=paths)
    return np.asarray(window.trace)
def work(n,configs=CORE):
    w=Replay(n,[421]);axis=axes(w.ref,w.b)['comp']
    start=perf_counter();w.evaluate('base')
    for tag,spec in configs.items():
        x=solve(w,tag,spec,axis)
    for r in w.results:r['pct']=100*(r['ape']/w.expected[421]-1)
    save('pilot/'+n+'.csv',w.results)
    print(n,round(perf_counter()-start,2),flush=True)
    return w.results
if __name__=='__main__':
    Path('pilot').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('pilot.csv',sum(pool.map(work,ALL),[]))
