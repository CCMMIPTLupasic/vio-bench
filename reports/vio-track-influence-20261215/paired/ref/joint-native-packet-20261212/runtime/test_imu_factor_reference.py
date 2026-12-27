import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from imu_factor_reference import BodyState,PreintegratedIMU,residual,body_pose_from_camera,camera_left_to_body_right_jacobian


G=np.array([0.,0.,-9.80665])


def measurement(R=np.eye(3),p=None,v=None,J=None):
    return PreintegratedIMU(1.,R,-.5*G if p is None else p,-G if v is None else v,
        np.zeros(6),np.zeros((9,6)) if J is None else J,np.eye(15))


def state(p=None,v=None,R=np.eye(3),bias=None):
    return BodyState(R,np.zeros(3) if p is None else p,np.zeros(3) if v is None else v,np.zeros(6) if bias is None else bias)


class IMUFactorContractTests(unittest.TestCase):
    def test_stationary_specific_force_and_gravity_cancel(self):
        np.testing.assert_allclose(residual(state(),state(),G,measurement()),0,atol=1e-12)

    def test_acceleration_constrains_scale_but_constant_velocity_does_not(self):
        for speed in (1.,2.,4.):
            vi=np.array([speed,0.,0.]);np.testing.assert_allclose(residual(state(v=vi),state(p=vi,v=vi),G,measurement()),0,atol=1e-12)
        a=np.array([.4,-.2,.1]);m=measurement(p=.5*(a-G),v=a-G)
        np.testing.assert_allclose(residual(state(),state(p=.5*a,v=a),G,m),0,atol=1e-12)
        self.assertGreater(np.linalg.norm(residual(state(),state(p=a,v=2*a),G,m)),.4)

    def test_world_gauge_rotation_translation_preserves_residual(self):
        a=np.array([.4,-.2,.1]);m=measurement(p=.5*(a-G),v=a-G)
        Q=Rotation.from_euler('xyz',[.3,-.2,.7]).as_matrix();t=np.array([2.,-3.,4.])
        np.testing.assert_allclose(residual(state(p=t,R=Q),state(p=Q@(.5*a)+t,v=Q@a,R=Q),Q@G,m),0,atol=1e-12)

    def test_first_order_bias_correction_and_bias_walk(self):
        J=np.zeros((9,6));J[:3,3:]=-np.eye(3);J[3:6,:3]=-.5*np.eye(3);J[6:9,:3]=-np.eye(3)
        ba=np.array([.1,-.05,.02]);bg=np.array([.003,-.002,.001]);bias=np.r_[ba,bg]
        m=measurement(J=J);Rj=Rotation.from_rotvec(-bg).as_matrix()
        first=state(bias=bias);second=state(p=-.5*ba,v=-ba,R=Rj,bias=bias)
        np.testing.assert_allclose(residual(first,second,G,m),0,atol=1e-12)
        shifted=state(p=second.p,v=second.v,R=second.R,bias=bias+np.r_[np.zeros(3),np.ones(3)*.01])
        np.testing.assert_allclose(residual(first,shifted,G,m)[9:],shifted.bias-first.bias,atol=1e-12)

    def test_camera_body_conversion_retains_metric_extrinsic(self):
        T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',[.1,.2,-.3]).as_matrix();T[:3,3]=[1,2,3]
        Tcb=np.eye(4);Tcb[:3,3]=[.2,-.1,.05]
        actual=body_pose_from_camera(T,Tcb)
        np.testing.assert_allclose(T@actual,Tcb,atol=1e-12)

    def test_correlated_covariance_whitening_matches_mahalanobis_error(self):
        rng=np.random.default_rng(0);A=rng.normal(size=(15,15));C=A@A.T+np.eye(15)
        m=measurement();m.covariance=C;m.__post_init__()
        first=state();second=state(p=np.array([.2,.1,-.3]),v=np.array([.4,-.2,.1]),bias=np.ones(6)*.001)
        raw=residual(first,second,G,m,whiten=False);white=residual(first,second,G,m)
        self.assertAlmostEqual(float(white@white),float(raw@np.linalg.solve(C,raw)),places=11)

    def test_camera_left_to_body_right_jacobian_has_correct_sign_and_arm(self):
        from scipy.linalg import expm,logm
        Tcw=np.eye(4);Tcw[:3,:3]=Rotation.from_euler('xyz',[.3,.2,-.4]).as_matrix();Tcw[:3,3]=[1,-2,.5]
        Tcb=np.eye(4);Tcb[:3,:3]=Rotation.from_euler('xyz',[.1,-.2,.05]).as_matrix();Tcb[:3,3]=[.2,-.1,.3]
        origin=body_pose_from_camera(Tcw,Tcb);columns=[];eps=1e-6
        for k in range(6):
            differences=[]
            for sign in (-1,1):
                delta=np.zeros(6);delta[k]=sign*eps;t=delta[:3];x,y,z=delta[3:]
                Xi=np.zeros((4,4));Xi[:3,:3]=[[0,-z,y],[z,0,-x],[-y,x,0]];Xi[:3,3]=t
                new=body_pose_from_camera(expm(Xi)@Tcw,Tcb);local=logm(np.linalg.inv(origin)@new).real
                differences.append(np.r_[[local[2,1],local[0,2],local[1,0]],local[:3,3]])
            columns.append((differences[1]-differences[0])/(2*eps))
        np.testing.assert_allclose(camera_left_to_body_right_jacobian(Tcb),np.asarray(columns).T,atol=1e-8)


if __name__=='__main__':unittest.main()
