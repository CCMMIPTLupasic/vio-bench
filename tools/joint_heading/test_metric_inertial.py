import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.linalg import block_diag
from .metric_inertial import (backproject_covariance,affine_transition,
    rotation_preintegration,rotation_residual,smooth_bias_covariance)


def test_backprojection_retains_cross_axes_and_local_likelihood():
    K=np.array([[200.,0,160],[0,220.,120],[0,0,1.]])
    uv=np.array([210.,85.]);rho=.2;C=np.array([[4.,1.],[1.,2.]])
    mean,cov,J=backproject_covariance(K,uv,rho,C,.0001,np.zeros(2))
    np.testing.assert_allclose(mean,[1.25,-35/44,5.])
    assert abs(cov[0,2])>0 and abs(cov[1,2])>0
    error=np.array([.1,-.2,.001]);S=block_diag(C,.0001)
    assert (J@error)@np.linalg.solve(cov,J@error)==pytest.approx(error@np.linalg.solve(S,error),rel=1e-10)
    _,far,_=backproject_covariance(K,uv,rho/2,C,.0001/16,np.zeros(2))
    assert far[0,0]>cov[0,0]


def test_affine_transition_matches_ou_and_integrated_constant_rate():
    A=-np.eye(3)*.2;c=np.array([.001,-.002,.003]);Q=np.eye(3)*1e-6;dt=.7
    F,d,P=affine_transition(A,c,Q,dt)
    np.testing.assert_allclose(F,np.eye(3)*np.exp(-.2*dt),atol=1e-12)
    np.testing.assert_allclose(d,c*(1-np.exp(-.2*dt))/.2,atol=1e-12)
    np.testing.assert_allclose(P,Q*(1-np.exp(-.4*dt))/.4,atol=1e-12)
    F,d,P=affine_transition(np.zeros((3,3)),c,Q,dt)
    np.testing.assert_allclose(d,c*dt);np.testing.assert_allclose(P,Q*dt)


def test_full_rotation_uses_body_frame_extrinsics_and_all_axes():
    Rbc=Rotation.from_rotvec([.2,-.4,.1]).as_matrix();Ri=Rotation.from_rotvec([.1,.2,-.3]).as_matrix()
    delta=Rotation.from_rotvec([.03,-.02,.04]).as_matrix();Rj=Ri@delta
    np.testing.assert_allclose(rotation_residual(Ri@Rbc,Rj@Rbc,delta,Rbc),0,atol=1e-12)
    error=np.array([.01,.02,-.03]);Rj=Rj@Rotation.from_rotvec(error).as_matrix()
    np.testing.assert_allclose(rotation_residual(Ri@Rbc,Rj@Rbc,delta,Rbc),error,atol=1e-12)


def test_preintegration_interpolates_bias_and_preserves_noise_units():
    dt=np.full(100,.01);b0=np.array([.01,0,0]);b1=np.array([.03,0,0])
    u=(np.arange(100)+.5)/100;rates=b0[None,:]+u[:,None]*(b1-b0)
    delta,P=rotation_preintegration(dt,rates,b0,b1,0.,np.eye(3)*1e-6)
    np.testing.assert_allclose(delta,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(P,np.eye(3)*1e-6,atol=1e-12)
    _,P2=rotation_preintegration(dt,np.zeros((100,3)),np.zeros(3),np.zeros(3),1.,np.eye(3)*1e-6)
    np.testing.assert_allclose(P2,P/4,atol=1e-12)


def test_smooth_prior_is_proper_and_matches_integrated_rate_process():
    t=np.array([0.,.2,.7]);C=smooth_bias_covariance(t,.003,.0001,.0002,.00001)
    assert np.linalg.eigvalsh(C).min()>0
    assert C[0,0]==pytest.approx(.003**2)
    expected=.003**2+(.0001*.7)**2+.0002**2*.7**3/3+.00001**2*.7
    assert C[-1,-1]==pytest.approx(expected)


def dynamics_packet(available_at_end=False):
    from .test_solver import synthetic
    from .packet import validate
    p=synthetic();a={k:v.copy() for k,v in p.data.items()};n=len(p.timestamps_s)-1
    a.update(bias_dynamics_A=np.zeros((n,3,3)),bias_dynamics_c=np.tile([.001,-.002,.003],(n,1)),
        bias_dynamics_Q=np.tile(np.eye(3)*1e-8,(n,1,1)),
        bias_dynamics_available_after_s=np.full(n,p.timestamps_s[-1]) if available_at_end else p.timestamps_s[1:].copy(),
        gyro_measurement_Q=np.tile(np.eye(3)*1e-6,(len(p.gyro_timestamps_s),1,1)))
    meta=dict(p.metadata,bias_dynamics_scope='conditional_affine_process',bias_dynamics_provenance='synthetic known affine process',
        gyro_covariance_scope='continuous_measurement_noise_density',gyro_covariance_provenance='synthetic known Q')
    return validate(a,meta)


def test_exported_dynamics_prefix_and_process_scope_are_strict():
    from .packet import validate
    p=dynamics_packet();short=p.prefix(2)
    assert short.bias_dynamics_A.shape==(2,3,3)
    with pytest.raises(ValueError,match='available|future'):dynamics_packet(True).prefix(2)
    with pytest.raises(ValueError,match='scope'):
        validate(dict(p.data),dict(p.metadata,gyro_covariance_scope='total_posterior'))
    a=dict(p.data);a['bias_dynamics_Q']=p.bias_dynamics_Q.copy();a['bias_dynamics_Q'][0,0,0]=-1
    with pytest.raises(ValueError,match='SPD|positive'):validate(a,dict(p.metadata))


def test_exported_dynamics_prior_tracks_affine_mean_without_gt():
    from .config import Config
    from .bias_model import BiasLayout
    p=dynamics_packet();cfg=Config.from_dict({'bias_model':'dynamics'})
    layout=BiasLayout(cfg,len(p.timestamps_s),[0,0,1],p.timestamps_s,dynamics=p.data)
    correction=np.linalg.solve(layout.prior,layout.target)
    expected=p.timestamps_s[:,None]*np.array([.001,-.002,.003])
    np.testing.assert_allclose(layout.decode(correction),expected,atol=1e-12)


def test_joint_metric_so3_recovers_three_bias_axes_and_keeps_missing_depth():
    from .test_solver import synthetic
    from .packet import validate
    from .config import Config
    from .solver import solve
    p=synthetic();a={k:v.copy() for k,v in p.data.items()};bias=np.array([.003,-.002,.004])
    a['gyro_omega_rad_s'][:]=[0,0,.03]+bias
    a['rho_precision'][:]=1e12;a['rho_precision'][a['is_query']]=0
    p=validate(a,dict(p.metadata))
    cfg=Config.from_dict(dict(visual_factor='metric3d',gyro_factor='so3',bias_model='constant',
        pixel_sigma=.001,gyro_noise_density=1e-5,rotation_floor_rad=1e-5,max_nfev=100))
    r=solve(p,cfg,'bias')
    assert r['success'] and r['metric_3d_observations']==40 and r['points_without_birth_depth']==10
    assert r['gyro_residual_dimension']==12 and r['covariance'] is not None
    np.testing.assert_allclose(r['bias'][-1],bias,atol=5e-5)


def test_old_heading_readiness_cannot_certify_so3_mode(tmp_path):
    from .test_solver import synthetic
    from .config import Config
    from .replay import run
    with pytest.raises(ValueError,match='SO3|so3'):
        run(synthetic(),Config.from_dict({'gyro_factor':'so3'}),tmp_path/'out')


def test_offline_metric_batch_writes_qualified_numeric_artifacts(tmp_path):
    from .test_solver import synthetic
    from .config import Config
    from .metric_replay import run_batch
    import json
    out=tmp_path/'batch'
    run_batch(synthetic(),Config.from_dict({'visual_factor':'metric3d','gyro_factor':'so3','bias_model':'constant'}),out,'bias')
    row=json.loads((out/'summary.json').read_text())
    assert row['scope']=='offline raw-factor window, not online/full-route VIO'
    assert row['metric_3d_observations']==50 and row['qualified']
    assert (out/'traj_tum.txt').exists()
