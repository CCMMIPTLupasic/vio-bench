import numpy as np
import pytest
from .config import Config
from .bias_model import BiasLayout


def test_common_and_heading_bias_share_one_correction_over_frames():
    c=Config.from_dict({'bias_model':'constant'})
    layout=BiasLayout(c,4,np.array([0.,0.,1.]))
    assert layout.size==3
    b=layout.decode(np.array([.001,.002,.003]))
    np.testing.assert_allclose(b,np.tile([.001,.002,.003],(4,1)))
    h=BiasLayout(Config.from_dict({'bias_model':'heading'}),4,np.array([0.,-1.,0.]))
    assert h.size==1
    np.testing.assert_allclose(h.decode(np.array([.002])),np.tile([0.,-.002,0.],(4,1)))


def test_random_walk_prior_matches_original_time_scaled_difference():
    c=Config.from_dict({});t=np.array([0.,.2,.7])
    layout=BiasLayout(c,3,np.array([0.,0.,1.]),times=t)
    x=np.arange(9)*.00001
    expected=np.r_[x[:3]/c.bias_prior_sigma,((x.reshape(3,3)[1:]-x.reshape(3,3)[:-1])/(c.bias_walk*np.sqrt(np.diff(t))[:,None])).ravel()]
    np.testing.assert_allclose(layout.prior@x,expected)


def test_heading_bound_applies_to_physical_bias_with_nonzero_prior():
    c=Config.from_dict({'bias_model':'heading','bias_prior_mean':[0,.09,0]})
    b=BiasLayout(c,2,np.array([0.,-1.,0.]))
    assert b.lower[0]==pytest.approx(-.01)
    assert b.upper[0]==pytest.approx(.19)
    assert np.abs(b.decode(b.upper)).max()<=c.bias_bound_rad_s+1e-10
