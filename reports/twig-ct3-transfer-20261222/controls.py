"""One fixed family of controls. Match depth and frame-pair quotas for guarded selection."""
import numpy as np
from evaluate import *
def quotas(bins,selected,draw):
    order=np.lexsort((draw,bins))
    count=np.bincount(bins)
    quota=np.bincount(bins[selected],minlength=len(count))
    rank=np.arange(len(draw))-(np.cumsum(count)-count)[bins[order]]
    out=np.zeros(len(draw),bool);out[order]=rank<quota[bins[order]]
    np.testing.assert_array_equal(np.bincount(bins[out],minlength=len(count)),quota)
    return out
def run_control(n,seeds=10):
    a=dict(np.load('inputs/'+n+'.npz'))
    options=graph_variants(a)
    g,xy=options['guard']
    m=a['meta'];v=a['rho']>0
    valid=np.flatnonzero(v)
    bins=np.unique(np.c_[m['source'][v],m['target'][v],np.floor(a['rho'][v]*a['fxB'])],axis=0,return_inverse=True)[1].ravel()
    variants={}
    for seed in range(seeds):
        r=np.random.default_rng(seed)
        u=quotas(bins,g[v],r.random(len(valid)))
        mask=np.zeros(len(g),bool);mask[valid[u]]=True
        variants['seed'+str(seed)]=mask,xy
    rows,_=test(a,variants)
    assert len(set((r['N'],r['pairs'],r['frames']) for r in rows))==1
    return [dict(route=n,**q)for q in rows]
if __name__=='__main__':
    out=[]
    for n in sys.argv[1:] or clips:
        out+=run_control(n)
    save('controls',out)
