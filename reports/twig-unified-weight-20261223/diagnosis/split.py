"""Cross over the packet output and downstream 4D prior, keeping the observation set fixed for each pose stream."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay_trial as ex
from tools.native_joint import velocity_window as vw
from unittest.mock import patch
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import csv
def run(route):
    history={}
    out=[]
    orig=vw._node
    prior=vw._prior
    def trial(model,swap=None):
        label=model if swap is None else model+'__prior_'+swap
        current={}
        def inject(t,q,gyro,velocity,force_mean,covariance,gain):
            C=prior(covariance,gain)
            assert t not in current
            current[t]=C
            if swap is None:
                return orig(t,q,gyro,velocity,force_mean,covariance,gain)
            np.testing.assert_allclose(C,history[model][t],atol=1.e-12)
            with patch.object(vw,'_prior',lambda *_:history[swap][t]):
                return orig(t,q,gyro,velocity,force_mean,covariance,gain)
        with patch.object(vw,'_node',inject):
            r=ex.task((route,[model],label))[0]
        p=Path('ct',route+'-'+model+'.npz')
        if swap is None:
            np.testing.assert_allclose(np.load(p)['path'],np.load(Path('..')/p)['path'],rtol=0.,atol=1.e-6)
            history[model]=current
        else:
            assert current.keys()==history[swap].keys()==history[model].keys()
            p.replace(Path('ct',route+'-'+label+'.npz'))
        out.append(dict(route=route,pose=model,prior=swap or model,ape=r['ape'],nodes=len(current),count=r['paired'],checksum=r['checksum']))
    trial('base')
    for m in ['empirical','base_all','empirical_all']:
        trial(m)
        trial(m,'base')
        trial('base',m)
    ex.save(route+'-split',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        rows=sum(pool.map(run,['garden','park','m3ed','summer','winter','rosario']),[])
    ex.save('split',rows)
