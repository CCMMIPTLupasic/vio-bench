import numpy as np
import pytest
from .temporal_calibration import calibrate


def stream(n=600):
    t=np.arange(n+1)*.1;v=(.1*np.sin(t[1:]*.3)+.04)*.1
    return t,v,.003*np.diff(t)+.02*v


def test_varying_turns_recover_bias_gain_with_longer_history():
    t,v,error=stream()
    r=calibrate(t,v,v+error,np.full(len(v),1e-8),prior_sigma=(.01,.1),information_floor=1.)
    np.testing.assert_allclose(r['posterior_mean'][:2],[.003,.02],atol=2e-6)
    assert r['gain_conditional_information']>1
    assert r['bias_conditional_information']>1
    assert r['retained_modes']==2


def test_constant_turn_cannot_identify_bias_and_gain_separately():
    t=np.arange(601)*.1;v=np.full(600,.01)
    r=calibrate(t,v,v+.003*.1+.02*v,np.full(600,1e-8))
    assert r['bias_conditional_information']<1e-8
    assert r['gain_conditional_information']<1e-8
    assert r['retained_modes']==1


def test_shared_visual_drift_does_not_average_into_certain_physical_bias():
    t,v,error=stream();g=v.copy();bad_visual=v+.004*np.diff(t)
    r=calibrate(t,bad_visual,g,np.full(len(v),1e-8),visual_drift_sigma=.01)
    assert r['bias_conditional_information']<1e-8
    assert np.sqrt(r['posterior_covariance'][0,0])>.002
    assert r['physical_bias_identifiable'] is False


def test_zero_quality_rows_add_no_information_and_no_posterior_is_recycled():
    t,v,error=stream(40);quality=np.ones(40);quality[20:]=0
    a=calibrate(t,v,v+error,np.full(40,1e-6),quality=quality)
    b=calibrate(t[:21],v[:20],v[:20]+error[:20],np.full(20,1e-6))
    np.testing.assert_allclose(a['posterior_mean'],b['posterior_mean'])
    assert a['posterior_recycled'] is False


def test_invalid_variance_quality_or_times_fail_explicitly():
    t,v,error=stream(20)
    with pytest.raises(ValueError):calibrate(t,v,v+error,np.zeros(20))
    with pytest.raises(ValueError):calibrate(t,v,v+error,np.ones(20),quality=np.full(20,1.1))


def test_weak_information_and_unphysical_fit_are_not_certified():
    t,v,error=stream(10)
    weak=calibrate(t,v,v+error,np.full(10,.1),information_floor=0.)
    assert weak['physical_bias_identifiable'] is False
    t,v,error=stream(600)
    invalid=calibrate(t,v,v+.5*v,np.full(600,1e-8))
    assert invalid['within_physical_bounds'] is False
    assert invalid['gain_releasable'] is False
