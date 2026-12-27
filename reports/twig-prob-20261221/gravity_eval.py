from replay_transfer import *
from tilt_test import TiltTest
from unittest.mock import patch
def trial(n):
    v,ref=dataset(n)
    out={}
    original=np.load('cache/'+n+'.npz')
    for key in ['off','full','low','long']:
        with patch('native.tilt_observer.TiltObserver',lambda:TiltTest(key)):
            u,trace=poses(ref,v['base'],RobustTurn(rate_correction=value()))
        if key=='off':
            np.testing.assert_array_equal(u,original['base_us'])
        else:out[key+'_us']=u
    np.savez_compressed('gravity/'+n+'.npz',**out)
    return run_one(n,source='gravity',dest='tilt')
if __name__=='__main__':
    for d in ['gravity','tilt']:Path(d).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('tilt.csv',sum(pool.map(trial,['ponds','sand','m3ed','city','summer','winter','rosario']),[]))
