"""Check counterfactual pose updates against a matrix exponential."""
import unittest
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from analyze_ba_snapshots import retract,body_points


class GeometryTests(unittest.TestCase):
    def test_left_retraction_and_camera_to_body_lever(self):
        poses=np.array([[1.,2.,3.,0.,0.,0.,1.],[-2.,.5,4.,.1,-.2,.3,.9]])
        poses[:,3:]=Rotation.from_quat(poses[:,3:]).as_quat()
        dx=np.array([[.2,-.4,.1,.15,-.22,.31]])
        result=retract(poses,dx,1)
        np.testing.assert_array_equal(result[0],poses[0])
        v,w=dx[0,:3],dx[0,3:]
        hat=np.zeros((4,4));hat[:3,3]=v
        hat[:3,:3]=[[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]]
        original=np.eye(4);original[:3,:3]=Rotation.from_quat(poses[1,3:]).as_matrix();original[:3,3]=poses[1,:3]
        expected=expm(hat)@original
        np.testing.assert_allclose(result[1,:3],expected[:3,3],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(result[1,3:]).as_matrix(),expected[:3,:3],atol=1e-12)
        Tcb=np.eye(4);Tcb[:3,:3]=Rotation.from_euler('y',.4).as_matrix();Tcb[:3,3]=[.2,.1,-.3]
        arm=np.array([.3,-.1,.6]);p,_=body_points(result,Tcb,arm)
        direct=np.linalg.inv(expected)@Tcb@np.r_[arm,1.]
        np.testing.assert_allclose(p[1],direct[:3],atol=1e-12)


if __name__=='__main__':unittest.main()
