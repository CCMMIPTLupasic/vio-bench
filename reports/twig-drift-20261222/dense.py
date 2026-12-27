"""Diagnostic at 4.17 Hz on routes with available intermediate frames."""
from robust_phase import *
def one_route(n):
    w=Replay(n)
    c=json.load(open('prior.json'))
    rows=[read(f'shift/{n}{i}-obs.csv')for i in range(8)]
    for phase in range(2):
        average(w,rows[phase::2],f'grid4_{phase}',c)
    for r in w.results:r.update(start=0,pct=100*(r['ape']/w.expected[r['seed']]-1))
    out=w.results.copy()
    for f in (.25,.5,.75):
        v,j=reset(n,f)
        for phase in range(2):
            a=[offsets(n,v,j,i)for i in range(phase,8,2)]
            average(v,a,f'grid4_{phase}',c)
            r=v.results[-1];r.update(start=f,pct=100*(r['ape']/v.expected[421]-1));out.append(r)
    save('trace/'+n+'-dense.csv',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('dense.csv',sum(pool.map(one_route,['sand','ponds','m3ed','city']),[]))
