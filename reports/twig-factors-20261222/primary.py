from bench import *
from contextlib import redirect_stdout
import io
def startup(n,j,seeds):
    if not j:return Replay(n,seeds)
    w,k=reset(n,j/32)
    w.w={seed:get_weights(w.t,np.load(OLD/f"features/{n}{'' if seed==421 else seed}.npz")['z'][k//2:])for seed in seeds}
    return w
def run_one(key):
    n,j=key
    name=Path('first')/f'{n}-{j}.csv'
    if name.exists():return read(name)
    start=perf_counter()
    with redirect_stdout(io.StringIO()):
        w=startup(n,j,range(421,429)if not j else [421])
        ax=axes(w.ref,w.b)['comp']
        if j and not np.isfinite(w.expected[421]):
            w.evaluate('reference')
            w.expected={r['seed']:r['ape']for r in w.results}
            w.paths['base']=w.paths['reference']
            w.targets['base']=w.targets['reference']
            for r in w.results:r['model']='base'
        else:w.evaluate('base')
        for tag,spec in CORE.items():
            if j and tag=='dense':continue
            tr=solve(w,tag,spec,ax)
        for r in w.results:
            r.update(origin=j/32,pct=100*(r['ape']/w.expected[r['seed']]-1))
            idx=list(w.w).index(r['seed'])
            assert r['paired']==w.results[idx]['paired'] and r['poses']==w.results[idx]['poses']
        save(name.with_suffix('.tmp'),w.results)
        name.with_suffix('.tmp').replace(name)
    print(n,j,len(w.results),round(perf_counter()-start,1),flush=True)
    return w.results
if __name__=='__main__':
    Path('first').mkdir(exist_ok=True)
    order=[0,8,16,24]+[i for i in range(1,25) if i%8]
    with ProcessPoolExecutor(max_workers=2)as pool:res=sum(pool.map(run_one,[(n,j)for j in order for n in ALL]),[])
    save('first.csv',res)
