"""Controlled change of the error in the motion test only; never used to claim APE."""
from filters import *
def measures(z,h):
    return {'base':estimate(z,h,'base'),'scale':estimate(z,h,'scale'),'beta':estimate(z,h,'beta'),**variants(z,h)}
def test(n):
    rows=[];d=dict(np.load(cache/f'{n}.npz'))
    N=len(d['v']);j=N//2;clock=d['edges'][1:]-d['edges'][j]
    original=measures(d['z'],d['h'])
    for frac in (.33,.66):
        k=int(N*frac)
        fit=dict(np.load(OLD/f'signals/{n}-fit.npz'))
        o=optical(d['edges'][1:k+1],{key:x[:k] for key,x in fit.items()})
        for key,x in o.items():np.testing.assert_allclose(d[key][:k],x,equal_nan=True)
        for key,x in measures(motion(d['t'][:k],d['v'][:k],d['f'][:k]),o['h']).items():
            np.testing.assert_allclose(original[key][:k],x)
    curves={'time':clock}
    for after in (-1,1):
        for kind in ('step','pixel'):
            for fixed in (False,True):
                sign=np.full(N,after)
                if not fixed:sign[:j]=-after
                if kind=='step':
                    fac=1-.10*sign;h=d['h']
                else:
                    # Effective disparity stress, +0.75 px means a shorter observed step.
                    fac=1/(1+.75*sign*d['h']);h=d['h']*fac
                z=motion(d['t'],d['v']*fac[:,None],d['f'])
                for key,x in measures(z,h).items():
                    if not fixed:curves[f'{kind}_{after}_{key}']=x
                    a=after*x[j:]
                    def delay(threshold):
                        idx=np.flatnonzero(np.convolve((a>threshold).astype(int),np.ones(3),mode='valid')>=3)
                        return clock[j+idx[0]+2] if len(idx) else ''
                    rows.append(dict(route=n,model=key,kind=kind,sign=after,fixed=int(fixed),before=x[j-1],end=x[-1],time=delay(0.),strong=delay(.005),fraction=np.mean(a>0.),horizon=clock[-1]))
    np.savez_compressed(cache/f'switch-{n}.npz',**curves)
    return rows
if __name__=='__main__':
    rows=sum(map(test,cams),[])
    save('switch.csv',rows)
    for r in rows:
        if r['route']=='sand' and not r['fixed']:
            print(r['kind'],r['sign'],r['model'],*[round(r[k],2) if r[k]!='' else '-' for k in ('time','strong','fraction')])
