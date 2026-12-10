import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from .packet import validate
from .config import Config
from .solver import solve


def synthetic(frames=5,duration=2.):
    rng=np.random.default_rng(16);t=np.linspace(0,duration,frames);T=np.tile(np.eye(4),(frames,1,1))
    T[:,:3,3]=np.column_stack([t*.3,t*.03,np.zeros(frames)])
    for i,x in enumerate(t):T[i,:3,:3]=R.from_rotvec([0,0,.03*x]).as_matrix()
    P=rng.uniform([-2,-1,4],[2,1,8],size=(10,3));K=np.array([[200.,0,160],[0,200.,120],[0,0,1.]])
    fs=[];ids=[];uv=[];rho=[]
    for i,Ti in enumerate(T):
        local=(P-Ti[:3,3])@Ti[:3,:3]
        fs.extend([i]*len(P));ids.extend(range(len(P)));uv.extend(local[:,:2]/local[:,2,None]*200+[160,120]);rho.extend(1/local[:,2])
    fs=np.array(fs);ids=np.array(ids);gt=np.arange(0,duration+.005,.005)
    data=dict(timestamps_s=t,intrinsics=K,seed_Twc=T,obs_frame=fs,point_ids=ids,uv=np.array(uv),rho=np.array(rho),rho_precision=np.full(len(fs),1e5),is_query=fs==0,available_after_s=t[fs],confidence=np.where(fs==0,np.nan,.9),gyro_timestamps_s=gt,gyro_omega_rad_s=np.tile([0,0,.033],(len(gt),1)))
    meta=dict(schema='vio-bench.joint-heading.v1',pose_frame='camera',T_body_camera=np.eye(4).tolist(),up_world=[0,0,1],forward_body=[1,0,0],seed_provenance='synthetic',confidence_provenance='synthetic')
    return validate(data,meta)


def test_config_rejects_unknown_invalid_and_fake_covariance_policy():
    with pytest.raises(ValueError):Config.from_dict({'imaginary':1})
    with pytest.raises(ValueError):Config.from_dict({'warmup_s':-1})
    with pytest.raises(ValueError):Config.from_dict({'confidence_mode':'visibility'})


def test_visual_solve_keeps_metric_geometry_and_does_not_read_gyro():
    p=synthetic();c=Config.from_dict({'max_nfev':12})
    r=solve(p,c,'visual')
    assert r['success'] and np.isfinite(r['poses']).all()
    assert np.max(np.abs(r['poses']-p.seed_Twc))<1e-5
    assert r['gyro_factors']==0


def test_joint_solve_moves_shared_pose_not_posthoc_heading_only():
    p=synthetic();c=Config.from_dict({'max_nfev':25,'bias_prior_sigma':.02})
    r=solve(p,c,'bias')
    assert r['gyro_factors']==len(p.timestamps_s)-1
    assert r['bias'].shape==(len(p.timestamps_s),3)
    assert r['objective_after']<=r['objective_before']+1e-8
    assert r['gain']==0
    assert r['calibration_data_rank']<=3
    assert r['covariance_status']!='damped_inverse'


def test_no_birth_depth_is_not_a_track_rejection():
    p=synthetic();a={k:v.copy() for k,v in p.data.items()};a['rho_precision'][a['is_query']]=0
    p=validate(a,dict(p.metadata));r=solve(p,Config.from_dict({'max_nfev':8}),'visual')
    assert r['points_without_birth_depth']==10
    assert r['used_points']==10


def finite_lifetime_packet():
    p=synthetic(frames=6,duration=2.5)
    a={k:v.copy() for k,v in p.data.items()};mask=a['obs_frame']<=3
    b={k:v[mask].copy() for k,v in a.items() if k in ('obs_frame','point_ids','uv','rho','rho_precision','is_query','available_after_s','confidence')}
    later=a['obs_frame']>=2
    for key in b:
        value=a[key][later].copy()
        if key=='point_ids':value+=10
        if key=='is_query':value=a['obs_frame'][later]==2
        b[key]=np.concatenate([b[key],value])
    return validate(dict(a,**b),dict(p.metadata))


def test_track_budget_covers_later_birth_cohorts_and_reports_insufficient_budget():
    p=finite_lifetime_packet()
    cfg=Config.from_dict({'max_points':12,'max_nfev':12})
    result=solve(p,cfg,'visual')
    assert result['covariance'] is not None
    assert any(result['point_ids']>=10) and any(result['point_ids']<10)
    with pytest.raises(ValueError,match='coverage'):
        solve(p,Config.from_dict({'max_points':10}),'visual')


def test_bias_prior_must_fit_physical_bound():
    with pytest.raises(ValueError,match='bias'):
        Config.from_dict({'bias_prior_mean':[0,0,.2],'bias_bound_rad_s':.1})


def test_gain_and_common_heading_bias_need_varying_angular_rate():
    from .demo import make_arrays
    cfg=Config.from_dict({'max_nfev':80})
    constant=solve(synthetic(),cfg,'bias_gain')
    varied=solve(validate(*make_arrays()),cfg,'bias_gain')
    assert constant['success'] and varied['success']
    assert constant['calibration_data_rank']==1
    assert varied['calibration_data_rank']==2
    assert varied['objective_after']<varied['objective_before']*.01


def test_idealized_excitation_recovers_injected_bias_and_gain_with_weak_priors():
    from .demo import make_arrays
    cfg=Config.from_dict({'max_nfev':100,'pixel_sigma':.001,'gyro_noise_density':1e-6,
        'rotation_floor_rad':1e-6,'bias_prior_sigma':1.,'gain_prior_sigma':1.,'bias_walk':1e-6})
    result=solve(validate(*make_arrays()),cfg,'bias_gain')
    assert result['success']
    assert result['bias'][-1,2]==pytest.approx(.003,abs=1e-5)
    assert result['gain']==pytest.approx(.02,abs=1e-5)


def test_saved_metric_window_converges_with_bounded_linear_solve():
    from pathlib import Path
    from .packet import load_packet
    p=load_packet(Path(__file__).parent/'fixtures/m3ed-w201-convergence.npz')
    cfg=Config.from_dict({'confidence_mode':'nominal','max_nfev':80})
    result=solve(p,cfg,'visual')
    assert result['success'],result['message']
    assert result['objective_after']<result['objective_before']*.01


@pytest.mark.parametrize('model,size',[('constant',3),('heading',1)])
def test_reduced_bias_is_shared_and_reduces_latent_dimension(model,size):
    result=solve(synthetic(),Config.from_dict({'bias_model':model,'max_nfev':80}),'bias')
    assert result['success'] and result['covariance'] is not None
    assert result['bias_parameter_count']==size
    np.testing.assert_allclose(result['bias'],np.tile(result['bias'][0],(5,1)))
    if model=='heading':np.testing.assert_allclose(result['bias'][:,:2],0,atol=1e-12)


def test_conditional_gain_information_rejects_constant_turn_but_accepts_excitation():
    from .demo import make_arrays
    cfg=Config.from_dict({'bias_model':'heading','max_nfev':100,'pixel_sigma':.001,
        'gyro_noise_density':1e-6,'rotation_floor_rad':1e-6})
    constant=solve(synthetic(),cfg,'bias_gain')
    varied=solve(validate(*make_arrays()),cfg,'bias_gain')
    assert constant['gain_conditional_data_information']<1e-4
    assert varied['success'] and varied['gain_conditional_data_information']>1.
