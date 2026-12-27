import numpy as np
import pytest
from tools.native_joint.scale_reference import apply_reference_gains


def test_piecewise_causal_gain_preserves_rotation_and_prefix():
    tr=np.c_[[0.,1.,2.],[0.,2.,4.],np.zeros((3,2)),np.tile([0.,0.,0.,1.],(3,1))]
    result=apply_reference_gains(tr,[.5,1.5,3.],[2.,.5,1000.])
    np.testing.assert_allclose(result[:,1],[0.,3.,5.5])
    np.testing.assert_array_equal(result[:,[0,4,5,6,7]],tr[:,[0,4,5,6,7]])
    np.testing.assert_array_equal(apply_reference_gains(tr[:2],[.5],[2.]),result[:2])
    with pytest.raises(ValueError):apply_reference_gains(tr,[.5],[-1.])
