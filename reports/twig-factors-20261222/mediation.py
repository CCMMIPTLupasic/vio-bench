"""Offline interventions at the two-step packet / window interface.
These have matched pair indices and may violate correlations. Diagnostic only."""
from reproduce import *
from signals import save

def one(n):
    a=observations(n);t=a['t']
    lag=delay(t,a['stamps'],a['rates'],np.load(f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    b=a.copy();b['stamps'],b['rates'],b['acc']=retime(t,a['stamps'],a['rates'],a['acc'],lag)
    src=[stored(n,False),stored(n,True)]
    result=[]
    for arm in [0,1]:
        h=src[arm]
        ref=dict(live=h['init'],gt=a['gt'],lever=np.zeros(3))
        flag=np.isfinite(h['cov']).all((1,2))
        other=src[1-arm];altflag=np.isfinite(other['cov']).all((1,2))
        for mode in ('full','gain1','swapgain','swapcov','swapboth','nocov','no_both'):
            x=h.copy()
            if mode in ('gain1','no_both','swapgain','swapboth'):
                x['gain']=other['gain']if mode.startswith('swap')else np.ones_like(h['gain'])
                beta=(x['gain']/h['gain']).repeat(2)
                x['pre']=h['pre'].copy()
                x['pre'][1:,1:4]=x['pre'][0,1:4]+np.cumsum(np.diff(h['pre'][:,1:4],axis=0)*beta[:,None],axis=0)
            if mode in ('swapcov','swapboth'):x['cov']=other['cov']
            if mode in ('nocov','no_both'):x['cov']=np.full_like(h['cov'],np.nan)
            path=replay_angle(b if arm else a,x)
            if mode=='full':np.testing.assert_allclose(path,h['base'],atol=1.e-7)
            m=score(ref,path);nc,ape=independent(ref,path)
            assert m['paired']==nc and abs(m['ape']-ape)<1.e-6
            result.append(dict(route=n,model='online' if arm else 'raw',mode=mode,packets=len(flag),solved=flag.sum(),only_this=(flag&~altflag).sum(),
                               gain=np.mean(h['gain']),eq1=np.mean(h['gain']==1),**m))
    return result
if __name__=='__main__':
    rows=[]
    for n in FOUR+SPOT+NEW:
        if n in NEW and not Path(f'held/{n}.csv').exists():continue
        output=one(n)
        print(n,[(r['solved'],r['packets'])for r in output if r['mode']=='full'],np.round([r['ape']for r in output],2).reshape(2,7),flush=True)
        rows+=output
    save('mediation.csv',rows)
