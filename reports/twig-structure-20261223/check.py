from direction import Direction
from scipy.spatial.transform import Rotation
import numpy as np
from stats_more import read
def test_direction_jacobian():
    rng=np.random.default_rng(42)
    idx=rng.integers(0,4,50);C=Rotation.random(4,random_state=rng).as_matrix()
    x=np.c_[rng.uniform(-.6,.6,(50,2)),np.ones(50)]
    obs=x.copy();obs[:,:2]+=rng.normal(0,.02,(50,2))
    factor=Direction(C,idx,x,obs,np.array([510.,530.]),np.ones(4))
    t=rng.normal(size=(4,3));r,J=factor.linear(t)
    np.testing.assert_allclose(np.sum(J*t[idx],axis=1),0.,atol=1.e-9)
    np.testing.assert_allclose(factor.residual(t*2)[0],r)
    for k in range(3):
        h=np.zeros_like(t);h[:,k]=1.e-6
        numeric=(factor.residual(t+h)[0]-factor.residual(t-h)[0])/2.e-6
        np.testing.assert_allclose(J[:,k],numeric,atol=1.e-6)
def test_records():
    a=read('comp_raw')
    assert len(a)==34*7
    for s,n in set((r['series'],r['route']) for r in a):
        rows=[r for r in a if r['series']==s and r['route']==n]
        assert len(rows)==7 and len(set(r['frames'] for r in rows))==1
        assert all(float(r['step'])<1.e-5 and float(r['cost'])<=float(r['initial']) and np.isfinite(float(r['ape'])) for r in rows)
