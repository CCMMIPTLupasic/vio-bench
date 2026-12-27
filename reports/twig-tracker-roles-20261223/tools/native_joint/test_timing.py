from types import SimpleNamespace
import numpy as np
import pytest
from tools.native_joint.timing import retained_camera_times


def test_deleted_keyframes_use_acquisition_times_not_buffer_positions():
    slam=SimpleNamespace(tlist=[10.,10.1,10.2,10.3,10.4,10.5],tstamps_=np.array([0,2,5]),frontend_stats={})
    np.testing.assert_equal(retained_camera_times(slam,3),[10.,10.2,10.5])
    assert slam.frontend_stats['joint_gyro_timing']['noncontiguous_mapping_seen']
    assert slam.frontend_stats['joint_gyro_timing']['latest_input_frame']==5


def test_dense_prefix_and_malformed_mapping():
    slam=SimpleNamespace(tlist=[0.,.1,.2,.3],tstamps_=np.array([0,1,2]),frontend_stats={})
    np.testing.assert_equal(retained_camera_times(slam,2),[0.,.1])
    for ids in [np.array([0,0]),np.array([0,4]),np.array([-1,1]),np.array([0.,1.]),np.array([1,0])]:
        slam.tstamps_=ids
        with pytest.raises(ValueError):retained_camera_times(slam,2)
