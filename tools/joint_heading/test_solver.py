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
