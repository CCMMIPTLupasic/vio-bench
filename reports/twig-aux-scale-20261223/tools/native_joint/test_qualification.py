import numpy as np
import pytest
from tools.native_joint.qualification import qualify
from tools.native_joint.evaluation import evaluate_case


def fixture():
    tr=np.c_[np.array([0.,.2,.3,.5]),np.arange(12).reshape(4,3)*.1,np.tile([0.,0.,0.,1.],(4,1))]
    joint=dict(steps=1,bias_estimated=True,latest_bias=[.001,0.,0.])
    stats=dict(frames=6,gyro_bias_ba=joint)
    iteration=dict(step_scale=1.,time_s=.5,max_gyro_time_used_s=.49,latest_bias=[.001,0.,0.],energy_before=1.,energy_after=.9)
    return stats,tr,[iteration]


def test_processed_inputs_and_retained_poses_are_distinct():
    stats,tr,iterations=fixture();receipt=qualify(stats,tr,iterations,6)
    assert receipt['processed_frames']==6 and receipt['retained_poses']==4
    stats['frames']=5
    with pytest.raises(ValueError,match='processed'):qualify(stats,tr,iterations,6)


def test_future_gyro_and_nonfinite_pose_cannot_be_qualified():
    stats,tr,iterations=fixture();iterations[0]['max_gyro_time_used_s']=.51
    with pytest.raises(ValueError,match='Future'):qualify(stats,tr,iterations,6)
    iterations[0]['max_gyro_time_used_s']=.49;tr[2,1]=np.nan
    with pytest.raises(ValueError,match='finite'):qualify(stats,tr,iterations,6)


def test_fresh_methods_with_different_keyframes_share_gt_support():
    t=np.arange(6)*.1;xyz=np.c_[t,t*t,t*t*t]
    gt=np.c_[t,xyz];full=np.c_[t,xyz,np.tile([0.,0.,0.,1.],(6,1))]
    retained=full[[0,2,3,5]]
    result=evaluate_case(gt,dict(visual=full,joint=retained),np.zeros(3))
    assert result['primary']['common_samples']==4
    assert result['primary']['variants']['joint']['ape_rmse_m']<1e-12
    assert result['primary']['variants']['visual']['ape_rmse_m']<1e-12
    assert result['timing_sensitivity']['available'] is False
