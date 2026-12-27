from coherent import *
from ablate import check
def split(n):
    a=load(n);k=(len(a['post'])//4)*2
    b=a.copy()
    for key in ('native','head','post','gyro','at','live'):b[key]=a[key][k:]
    for key in ('log','cov'):b[key]=a[key][k//2:]
    assert b['post'][0,0]==b['head'][0,0]==b['native'][0,0]
    assert len(b['post'])==len(b['cov'])*2+1
    # No published anchor exists until the first post-reset packet is ready.
    warm=int(np.searchsorted(b['at'],b['post'][0,0]))
    b['at']=b['at'].copy()
    b['at'][:warm]=-np.inf
    o,_=replay(b,None);p,_=apply(b,Policy())
    base=np.load(here/'runs'/(n+'-observer.npz'))['p']
    new=np.load(out/(n+'-agree.npz'))['p']
    rows=[]
    for tag,sl,x,y in [('first',slice(None,k),base[:k],new[:k]),('second',slice(k,None),base[k:],new[k:]),('restart',slice(k+warm,None),o[warm:],p[warm:])]:
        data={**a,'live':a['live'][sl]}
        r=check(n,x,data);s=check(n,y,data)
        rows.append(dict(route=n,tag=tag,paired=s['paired'],observer=r['ape'],ape=s['ape'],pct_ape=100*(s['ape']/r['ape']-1)))
        print(n,tag,round(rows[-1]['pct_ape'],2),flush=True)
    np.savez_compressed(out/(n+'-restart.npz'),observer=o,p=p)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save(out/'split.csv',sum(pool.map(split,e.routes),[]))
