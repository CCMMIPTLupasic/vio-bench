"""Mirrored points within one directed pair. Report transverse residual only."""
from spatial import *
from scipy.spatial import cKDTree
def task(args):
    s,n=args;os.chdir(ROOT/s)
    a,m,*_=setup(n)
    v=a['target']-a['K'][:2,2]
    error=reference(a,'slerp')
    raw=error(a['target'])
    corrected=a['target'].copy();corrected[m]-=np.load(n+'-shifts.npz')['local']
    after=error(corrected)
    rowid=100*a['s']+a['t']
    out=[]
    for ax in [0,1]:
        left=[];right=[]
        for pair in np.unique(rowid[m]):
            idx=np.flatnonzero(m&(rowid==pair)&np.isfinite(raw))
            l=idx[v[idx,ax]<0];r=idx[v[idx,ax]>0]
            if not len(l)*len(r):continue
            # One-to-one, mirror within 40 pixels, source depths within factor 1.5.
            mir=v[l].copy();mir[:,ax]*=-1
            dist=norm(mir[:,None]-v[r][None])
            depth=np.abs(np.log(a['rho'][l,None]/a['rho'][r][None]))
            good=(dist<40)&(depth<np.log(1.5))
            i,j=np.where(good);L=set();R=set()
            for rank in np.argsort(dist[i,j]):
                x,y=l[i[rank]],r[j[rank]]
                if x not in L and y not in R:
                    left.append(x);right.append(y);L.add(x);R.add(y)
        if not left:continue
        row=dict(series=s,route=n,platform='spot' if n.startswith('spot')else 'car',axis='x' if not ax else 'y',N=len(left))
        for mode,e in [('raw',raw),('local',after)]:
            row.update({mode+'_low':np.median(e[left]),mode+'_high':np.median(e[right]),mode+'_diff':np.median(e[right]-e[left]),mode+'_high_larger':np.mean(e[right]>e[left])})
        out.append(row)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        out=sum(pool.map(task,cases()),[])
    save('sides',out)
    for p in ['car','spot']:
        for ax in 'xy':
            v=[r for r in out if r['platform']==p and r['axis']==ax]
            print(p,ax,len(v),sum(x['N']for x in v),sum(x['raw_diff']>0 for x in v),*[round(np.median([r[k]for r in v]),4)for k in list(v[0])[5:]])
