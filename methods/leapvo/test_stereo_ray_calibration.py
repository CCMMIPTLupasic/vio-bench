import unittest,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from stereo_ray_calibration import RayCalibration,inverse_depth
K=np.array([[350.,0,335.5],[0,350.,187.5],[0,0,1.]])
def config(T):return dict(schema=1,reference='unchanged_left_rectified_pixels',K=K.tolist(),T_right_from_left=T.tolist(),raw_fB=42.)
def rig():T=np.eye(4);T[0,3]=-.12;return T
class RayCalibrationTests(unittest.TestCase):
 def test_rectified_identity_preserves_depth_and_precision(self):
  xy=np.array([[100.,100.],[300,200],[550,250]]);rho=np.array([.1,.25,1.]);c=RayCalibration(config(rig()));p,v,w,_=c.apply(xy,rho,np.ones(3,bool));np.testing.assert_allclose(p,rho,atol=1e-15);np.testing.assert_allclose(w,1,atol=1e-9);self.assertTrue(v.all())
 def test_correct_pose_recovers_synthetic_metric_depth_with_nonparallel_rays(self):
  T=rig();T[:3,:3]=Rotation.from_rotvec([.002,.005,-.001]).as_matrix();T[1:3,3]=[.0003,.001];points=np.array([[-1.,-.2,4.],[.3,.5,8.],[1.,-.1,12.]])
  project=lambda p:p[:,:2]/p[:,2:]*[350,350]+[335.5,187.5]
  left=project(points);right=project(points@T[:3,:3].T+T[:3,3]);rho,v=inverse_depth(left,right,K,T);np.testing.assert_allclose(rho,1/points[:,2],atol=1e-13);self.assertTrue(v.all())
 def test_mismatched_right_y_matches_independent_nonlinear_least_squares(self):
  T=rig();T[:3,:3]=Rotation.from_rotvec([.002,.005,-.001]).as_matrix();T[1:3,3]=[.0003,.001];left=np.array([[200.,150.]]);right=np.array([[190.,150.]])
  rho,v=inverse_depth(left,right,K,T);ray=np.r_[(left[0]-[335.5,187.5])/350,1.];A=T[:3,:3]@ray
  def fun(r):q=A+r[0]*T[:3,3];return q[:2]/q[2]*350+[335.5,187.5]-right[0]
  expected=least_squares(fun,[.2],xtol=1e-13,ftol=1e-13,gtol=1e-13).x[0];self.assertTrue(v[0]);np.testing.assert_allclose(rho[0],expected,atol=2e-9)
 def test_control_changes_only_depth_means_and_keeps_common_weights_and_gate(self):
  T=rig();T[:3,:3]=Rotation.from_rotvec([0,.005,0]).as_matrix();c=RayCalibration(config(T));xy=np.array([[200.,150.],[350,200],[500,250]]);raw=np.array([.01,.2,.3]);mask=np.ones(3,bool);a,va,wa,_=c.apply(xy,raw,mask);b,vb,wb,_=c.apply(xy,raw,mask,'weights_gate_control');np.testing.assert_array_equal(va,vb);np.testing.assert_array_equal(wa,wb);np.testing.assert_array_equal(b[vb],raw[vb]);self.assertGreater(np.max(abs(a[va]-b[vb])),.01)
 def test_invalid_depths_are_dropped_without_clamping_or_fake_prior(self):
  c=RayCalibration(config(rig()));x=np.array([[100,100],[300,200],[400,200]],float);p,v,w,s=c.apply(x,np.array([-.2,np.nan,.1]),np.ones(3,bool));np.testing.assert_array_equal(v,[False,False,True]);np.testing.assert_array_equal(p[:2],0);np.testing.assert_array_equal(w[:2],0)
 def test_nonphysical_calibration_and_unexpected_variant_fail(self):
  p=config(rig());p['T_right_from_left'][0][0]=-1
  with self.assertRaises(ValueError):RayCalibration(p)
  c=RayCalibration(config(rig()))
  with self.assertRaises(ValueError):c.apply(np.zeros((1,2)),np.ones(1),np.ones(1,bool),'unknown')
if __name__=='__main__':unittest.main()
