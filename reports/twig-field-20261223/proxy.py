from distribution import *
from scipy.stats import rankdata
def build(pair):
    s,n=pair;os.chdir(ROOT/s)
    a,m,*_=setup(n)
    e=reference(a,'slerp')(a['target'])
    use=m&np.isfinite(e)
    z=a['depth'][:,2][use]
    np.testing.assert_allclose(abs(np.load(n+'-dist.npz')['raw']),e[use])
    return z
def analyze(typ):
    d=load_cases(typ)
    z=np.concatenate([build(p)for p in cases()if (p[1].startswith('spot'))==(typ=='spot')])
    d['scatter']=z
    groups=10000*d['clip']+100*d['s']+d['t']
    out=[]
    for lo,hi in [(1,2),(3,5),(6,9)]:
        for key in ['mad60','scatter','gap60']:
            value=d[key];good=(d['age']>=lo)&(d['age']<=hi)&np.isfinite(value)
            for pairwise in (False,True):
                if pairwise:
                    k=np.full(len(z),-1)
                    ids=np.flatnonzero(good)
                    idx=ids[np.argsort(groups[ids],kind='stable')]
                    for chunk in np.split(idx,np.flatnonzero(np.diff(groups[idx]))+1):
                        if len(chunk)<8:continue
                        k[chunk]=np.floor(4*(rankdata(value[chunk])-.5)/len(chunk)).astype(int)
                else:
                    k=np.searchsorted(np.quantile(value[good],[.25,.5,.75]),value)
                for q in range(4):
                    mask=good&(k==q);v=abs(d['raw'][mask])
                    out.append(dict(group=typ,age=str(lo)+'-'+str(hi),stat=key,within_pair=int(pairwise),quartile=q+1,N=len(v),median_stat=np.median(value[mask]),p50=np.median(v),p95=np.percentile(v,95),over2=np.mean(v>2)))
    return out
if __name__=='__main__':save(str(ROOT/'proxy'),analyze('car')+analyze('spot'))
