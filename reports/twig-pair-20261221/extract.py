import sys,pathlib,inspect
from pathlib import Path
sys.path[:0]=[str(Path('..')/('twig-scale-'+s+'-20261221')) for s in ('adapt','physics')]
from run import *
if __name__=="__main__":
    with open('reference.py','w') as f:
        f.write("""import numpy as np
from scipy.spatial.transform import Rotation
from native.anchor_stream import Anchor
from native.horizon_scale import HorizonScale

""")
        for fun in [e.publish,e.pairs,e.norm,e.rms,e.align,e.score,e.validate,independent]:
            f.write(inspect.getsource(fun)+'\n')
    for n in cams:
        a=load(n); d=dict(np.load(cache/f'{n}.npz'))
        ref=np.load(OLD/f'paths/{n}-strict.npz')['p']
        b=estimate(d['z'],d['h'],'base')
        p=replay_cached(a,d,b,d['s'],True)
        print(n,len(d['t']),np.median(np.diff(d['t'])),e.validate(p,ref),e.score(a,p)['ape'],flush=True)
        np.savez_compressed('data/'+n+'.npz',**{k:a[k] for k in ('stamps','acc','native','gyro','cov','log','head','at')},poses=d['poses'],s=d['s'])
        np.savez_compressed('data/'+n+'-eval.npz',gt=a['gt'][:,:4],lever=a['lever'],live=ref)
