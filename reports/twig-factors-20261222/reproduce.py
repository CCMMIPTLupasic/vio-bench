"""Offline check from recorded observations, including a second APE implementation."""
from factorial import replay_angle
from signals import data,FOUR,SPOT,score,independent,read
from clock_model import delay,retime
from translation import initialize
from pathlib import Path
import numpy as np
from hashlib import sha256
NEW=['easy2','sand2','road1','plaza']
def observations(n):
    if n not in NEW:return data(n)
    a=dict(np.load(f'held/{n}-data.npz'))
    a['gt']=np.load(f'external/frames/{n}/reference.npz')['gt']
    return a
def stored(n,online):
    name=('online' if online else 'base')
    folder='held' if n in NEW else ('sensitivity' if online else 'rebuild')
    return dict(np.load(f'{folder}/{n}-{name}.npz'))
def replay(n):
    a=observations(n);t=a['t']
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    lag=delay(t,a['stamps'],a['rates'],np.load(f'optical/{n}.npz')['pnp'][:,:3])
    ref=np.load(f'held/{n}-clock.npy') if n in NEW else np.load(f'clocks/{n}.npz')['pnp']
    np.testing.assert_allclose(lag,ref,atol=1.e-8)
    rows=read(f'held/{n}.csv' if n in NEW else f'sensitivity/{n}-0000.csv')
    scores=[]
    for online in (False,True):
        b={k:a[k] for k in ('t','T','K','stamps','rates','acc')}
        if online:
            b['stamps'],b['rates'],b['acc']=retime(t,b['stamps'],b['rates'],b['acc'],lag[:,0])
        h=stored(n,online)
        init,ok=initialize(b,obs)
        np.testing.assert_allclose(init,h['init'],rtol=0,atol=1.e-6)
        np.testing.assert_array_equal(ok,h['valid'])
        path=replay_angle(b,h)
        np.testing.assert_allclose(path,h['base'],atol=1.e-6,rtol=0)
        ref=dict(live=init,gt=a['gt'],lever=np.zeros(3))
        m=score(ref,path);nc,ape=independent(ref,path)
        row=next(x for x in rows if x['model']==('online' if online else 'base' if n in NEW else 'raw'))
        assert nc==int(row['paired'])==m['paired']
        np.testing.assert_allclose([ape,m['ape']],float(row['ape']),atol=1.e-6,rtol=0)
        scores.append(ape)
    print(n,len(t),nc,np.round(scores,5),flush=True)
if __name__=='__main__':
    for line in Path('protocol.sha256').read_text().splitlines():
        h,s=line.split()
        assert sha256(Path(s).read_bytes()).hexdigest()==h,s
    for n in FOUR+SPOT+NEW:
        if n=='sand2':
            print(n,'withheld reference, see replay_stream.py');continue
        replay(n)
