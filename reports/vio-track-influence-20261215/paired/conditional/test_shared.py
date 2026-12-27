import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from shared import Integrator
from analyze import CASES
from tools.track_influence.conditional import combine
from bounded import HeadCorrection
from tools.track_influence.conditional_step import HeadCorrection as RepoCorrection

def test_forward_mixing():
    rng=np.random.default_rng(20261215)
    p,q=(np.column_stack([np.arange(100),rng.normal(size=(100,3)),Rotation.random(100,random_state=i).as_quat()]) for i in [31,82])
    model=Integrator()
    out=np.stack([model.push(a,b) for a,b in zip(p,q)])
    np.testing.assert_allclose(out,combine(p,q,"body"),rtol=0,atol=2e-13)
    np.testing.assert_array_equal(out[:,4:],p[:,4:])
    with pytest.raises(ValueError):
        model.push(p[-1],q[-1])
    with pytest.raises(ValueError):
        model.push(p[50],q[51])

def test_shift_independent_of_previous_gauge():
    rng=np.random.default_rng(1)
    for start in [0,34]:
        repo,original=RepoCorrection(),HeadCorrection()
        cutoff=max(start,10)
        for k in range(cutoff,100,2):
            d=rng.standard_normal((min(k,15),3))
            begin=start if k==cutoff else k-1
            r=repo.step(d,k+1,begin,k,8)
            base=original.step(d+1000,k+1,begin,k,8)
            np.testing.assert_allclose(r,base,rtol=0,atol=3e-13)
            if k>cutoff:
                np.testing.assert_allclose(r,d[-2:]-d[-min(k-start,8)-1])
