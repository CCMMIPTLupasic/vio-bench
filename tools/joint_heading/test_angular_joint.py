import numpy as np
import pytest
from .angular_joint import AngularConfig,fit_angular


def test_noise_free_shared_heading_recovery_in_both_visual_modes():
    t=np.linspace(0,5,21);psi=.1*t+.02*np.sin(t);g=np.diff(psi)
    cfg=AngularConfig(estimate_gain=False,visual_drift_sigma=None)
    for mode,v in [('increment',np.diff(psi)),('heading',psi[1:])]:
        r=fit_angular(t,v,g,.01,.003,cfg,visual_mode=mode)
        assert r['success'] and r['within_physical_bounds']
        np.testing.assert_allclose(r['heading'],psi,atol=1e-8)
        assert r['heading_end_sigma']>0


def test_latent_angles_avoid_noisy_regressor_gain_attenuation():
    rng=np.random.default_rng(42);n=800;t=np.arange(n+1)*.1
    true=rng.normal(.01,.05,n);v=true+rng.normal(0,.02,n);g=1.1*true+rng.normal(0,.001,n)
    cfg=AngularConfig(bias_sigma=1e-6,bias_walk=1e-7,bias_block_s=1000.,gain_sigma=.3,gain_bound=.4,visual_drift_sigma=None)
    r=fit_angular(t,v,g,.02,.001,cfg,visual_mode='increment')
    naive=float(np.dot(v,g)/np.dot(v,v)-1)
    assert r['success'] and abs(r['gain']-.1)<.03
    assert abs(r['gain']-.1)<abs(naive-.1)


def test_shared_visual_drift_keeps_heading_uncertainty_and_bias_ambiguity():
    t=np.arange(101)*.1;psi=.02*t
    common=dict(estimate_gain=False,bias_block_s=100.,drift_block_s=100.)
    narrow=fit_angular(t,(psi+.008*t)[1:],np.diff(psi),.001,.001,AngularConfig(**common,visual_drift_sigma=None),visual_mode='heading')
    broad=fit_angular(t,(psi+.008*t)[1:],np.diff(psi),.001,.001,AngularConfig(**common,visual_drift_sigma=.01),visual_mode='heading')
    assert broad['heading_end_sigma']>5*narrow['heading_end_sigma']
    assert abs(broad['heading'][-1]-psi[-1])<3*broad['heading_end_sigma']


def test_zero_quality_both_channels_is_not_damped_into_a_solution():
    t=np.arange(11)*.1;v=np.zeros(10)
    with pytest.raises(ValueError,match='support|singular'):
        fit_angular(t,v,v,.01,.01,AngularConfig(),visual_mode='increment',visual_quality=v,gyro_quality=v)


def test_one_interval_covariance_marginalizes_bias_instead_of_fixing_it():
    t=np.array([0.,1.]);sv=.01;sg=.002;sb=.003
    r=fit_angular(t,np.array([.1]),np.array([.11]),sv,sg,AngularConfig(estimate_gain=False,bias_sigma=sb,visual_drift_sigma=None),visual_mode='increment')
    variance=1/(1/sv**2+1/(sg**2+sb**2))
    expected=variance*(.1/sv**2+.11/(sg**2+sb**2))
    assert r['heading'][-1]==pytest.approx(expected,abs=1e-10)
    assert r['heading_end_sigma']**2==pytest.approx(variance,rel=1e-8)


def test_student_t_rejects_independent_visual_spikes_without_dropping_gyro():
    rng=np.random.default_rng(7);t=np.arange(81)*.1;psi=.03*t+.05*np.sin(t)
    v=psi[1:]+rng.normal(0,.005,80);v[::8]+=.3
    g=np.diff(psi)+rng.normal(0,.001,80)
    common=dict(estimate_gain=False,bias_sigma=.0001,visual_drift_sigma=None)
    plain=fit_angular(t,v,g,.01,.002,AngularConfig(**common),visual_mode='heading')
    robust=fit_angular(t,v,g,.01,.002,AngularConfig(**common,student_t_df=4.,max_irls=50),visual_mode='heading')
    assert robust['success']
    assert np.sqrt(np.mean((robust['heading']-psi)**2))<.6*np.sqrt(np.mean((plain['heading']-psi)**2))
    assert np.max(np.diff(robust['objective_history']))<1e-7


def test_single_covariance_sample_retains_endpoint():
    t=np.arange(11)*.1
    r=fit_angular(t,np.zeros(10),np.zeros(10),.01,.01,
        AngularConfig(covariance_points=1,estimate_gain=False),visual_mode='increment')
    assert r['heading_covariance_frames'].tolist()==[10]
    assert np.isfinite(r['heading_end_sigma'])


def test_conflicting_channels_do_not_qualify_inferior_gain_basin():
    cfg=AngularConfig(visual_drift_sigma=None,bias_sigma=1e-9,bias_walk=1e-10)
    args=([0.,.1],[.04523646189916114],[-.01040683614439929],.001012350058089654,.0004807934275071397)
    r=fit_angular(*args,cfg,visual_mode='increment')
    assert r['objective']<1231.801
    assert not r['within_physical_bounds']
