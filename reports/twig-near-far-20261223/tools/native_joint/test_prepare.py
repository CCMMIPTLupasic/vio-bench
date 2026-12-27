import ast
import pytest
from tools.native_joint.prepare import patch


def test_only_joint_gyro_call_uses_selected_acquisition_times():
    code='''def make_ba(ba_mod,slam):
    pops, kernel_w = ba_mod.pops, ba_mod.compute_kernel_weight
    if slam.gyro_bias_ba.active(float(slam.tlist[n+fixedp-1])):
        return torch_joint_step(slam.gyro_bias_ba,poses,slam.tlist,fixedp,S,y,ep)
'''
    result=patch(code);ast.parse(result)
    assert result.count('retained_camera_times(slam,n+fixedp)')==2
    assert 'poses,slam.tlist,fixedp' not in result
    with pytest.raises(ValueError):patch(result)
