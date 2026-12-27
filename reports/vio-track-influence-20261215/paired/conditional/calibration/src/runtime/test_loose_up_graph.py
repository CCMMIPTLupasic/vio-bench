"""Independent geometry/optimizer tests for the loose gravity graph, CPU only."""
import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from loose_up_graph import LooseConfig,gravity_directions,rotation_terms,profile_translation,fuse,unit

class LooseGraphTests(unittest.TestCase):
 def test_relative_and_gravity_jacobians(self):
  rng=np.random.default_rng(9);R=Rotation.from_rotvec(rng.normal(0,.2,(4,3))).as_matrix();Q=Rotation.from_rotvec(rng.normal(0,.2,(3,3))).as_matrix();up=unit(rng.normal(size=(4,3)));g=unit([.1,-.2,1.]);sig=np.full(3,.1);w=np.array([1.,2,3,4]);rv,ru,Ji,Jj,Ju=rotation_terms(R,Q,up,g,sig,w);eps=1e-7
  for i in range(3):
   for k in range(3):
    h=np.eye(3)[k]*eps;a=R.copy();a[i]=R[i]@Rotation.from_rotvec(h).as_matrix();b=R.copy();b[i]=R[i]@Rotation.from_rotvec(-h).as_matrix();ap=rotation_terms(a,Q,up,g,sig,w);am=rotation_terms(b,Q,up,g,sig,w);np.testing.assert_allclose((ap[0][i]-am[0][i])/(2*eps),Ji[i,:,k],atol=2e-7)
    a=R.copy();a[i+1]=R[i+1]@Rotation.from_rotvec(h).as_matrix();b=R.copy();b[i+1]=R[i+1]@Rotation.from_rotvec(-h).as_matrix();ap=rotation_terms(a,Q,up,g,sig,w);am=rotation_terms(b,Q,up,g,sig,w);np.testing.assert_allclose((ap[0][i]-am[0][i])/(2*eps),Jj[i,:,k],atol=2e-7)
    a=R.copy();a[i]=R[i]@Rotation.from_rotvec(h).as_matrix();b=R.copy();b[i]=R[i]@Rotation.from_rotvec(-h).as_matrix();ap=rotation_terms(a,Q,up,g,sig,w);am=rotation_terms(b,Q,up,g,sig,w);np.testing.assert_allclose((ap[1][i]-am[1][i])/(2*eps),Ju[i,:,k],atol=2e-7)
 def trajectory(self):
  n=150;t=np.arange(n)*.1;R=Rotation.from_rotvec(np.c_[np.zeros(n),np.linspace(0,-.1,n),np.zeros(n)]).as_matrix();local=np.tile([.05,0,0],(n-1,1));p=np.vstack([np.zeros(3),np.cumsum(np.einsum('nij,nj->ni',R[:-1],local),axis=0)]);return t,p,R
 def test_no_gravity_reproduces_visual_pose_chain(self):
  t,p,R=self.trajectory();q,S,s=fuse(t,p,R,np.tile([0,0,1.],(len(t),1)),np.zeros(len(t)),np.zeros((len(t),3)));np.testing.assert_allclose(q,p,atol=1e-12);np.testing.assert_array_equal(S,R);self.assertEqual(s['status'],'no_gravity')
 def test_gravity_removes_part_of_synthetic_tilt_drift(self):
  t,p,R=self.trajectory();up=np.tile([0,0,1.],(len(t),1));q,S,s=fuse(t,p,R,up,np.ones(len(t)),np.zeros_like(up));self.assertLess(abs(q[-1,2]),abs(p[-1,2])*.85);np.testing.assert_array_equal(S[0],R[0]);self.assertFalse(s['accelerometer_velocity_used']);self.assertTrue(all(x['cost_after']<=x['cost_before']+1e-9 for x in s['trace']if x['accepted']))
 def test_global_frame_equivariance(self):
  t,p,R=self.trajectory();up=np.tile([0,0,1.],(len(t),1));a,A,_=fuse(t,p,R,up,np.ones(len(t)),np.zeros_like(up));C=Rotation.from_rotvec([.4,-.2,.1]).as_matrix();shift=np.array([1.,3.,-2]);b,B,_=fuse(t,p@C.T+shift,C@R,up,np.ones(len(t)),np.zeros_like(up));np.testing.assert_allclose(b,a@C.T+shift,atol=1e-8);np.testing.assert_allclose(B,C@A,atol=1e-8)
 def test_gravity_factor_does_not_observe_yaw(self):
  R=np.tile(np.eye(3),(2,1,1));up=np.tile([0,0,1.],(2,1));rv,ru,_,_,J=rotation_terms(R,R[:1],up,np.array([0,0,1]),np.ones(1),np.ones(2));np.testing.assert_allclose(J@np.array([0,0,1]),0);self.assertEqual(np.linalg.matrix_rank(J[1]),2)
 def test_nhc_closed_form_matches_joint_normal_solve(self):
  c=replace(LooseConfig(),robust_k=1e8);d=np.array([[1.,.04,.03],[-.2,.01,-.02]]);dt=np.array([.1,.2]);R=Rotation.from_rotvec([.1,.4,-.2]).as_matrix();out,s=profile_translation(d,dt,R,np.zeros((3,3)),c);A=R.T[1:]
  for i in range(2):
   H=np.eye(3)/(c.visual_translation_density**2*dt[i])+A.T@A/(c.nhc_displacement_density**2*dt[i]);rhs=d[i]/(c.visual_translation_density**2*dt[i]);np.testing.assert_allclose(out[i],np.linalg.solve(H,rhs),atol=1e-12)
 def test_nhc_forward_reverse_and_chassis_axes(self):
  R=Rotation.from_euler('z',90,degrees=True).as_matrix();d=np.array([[.1,1.,.1],[-.1,-1.,-.1]]);out,s=profile_translation(d,np.array([.1,.1]),R,np.zeros((3,3)));np.testing.assert_allclose((out@R)[:,0],(d@R)[:,0]);np.testing.assert_allclose(out[0],-out[1]);self.assertTrue(np.linalg.norm(out[0]-d[0])>0)
 def test_nhc_outliers_softened_and_origin_uncertainty_not_ignored(self):
  d=np.array([[.1,0,5.]]);dt=np.array([.1]);a,_=profile_translation(d,dt,np.eye(3),np.zeros((2,3)),replace(LooseConfig(),robust_k=1e8));b,_=profile_translation(d,dt,np.eye(3),np.zeros((2,3)));self.assertGreater(b[0,2],a[0,2]);slow,_=profile_translation(d,dt,np.eye(3),np.zeros((2,3)));fast,_=profile_translation(d,dt,np.eye(3),np.ones((2,3)));self.assertGreater(fast[0,2],slow[0,2])
 def imu(self):
  t=np.arange(201)*.005;return np.c_[t*1e9,np.zeros((len(t),3)),np.tile([0,0,9.80665],(len(t),1))]
 def test_constant_gravity_filter_has_no_velocity_state(self):
  m=self.imu();u,c,w,s=gravity_directions(m,np.arange(0,1,.1));np.testing.assert_allclose(u,np.tile([0,0,1.],(10,1)));self.assertTrue((c>0).all());self.assertFalse(s['velocity_integrated'])
 def test_force_filter_does_not_read_future_values(self):
  a=self.imu();b=a.copy();b[b[:,0]>.7e9,1:4]=10.;b[b[:,0]>.7e9,4:7]=[0,9.80665,0];u,*_=gravity_directions(a,np.array([.2,.7]));v,*_=gravity_directions(b,np.array([.2,.7]));np.testing.assert_array_equal(u,v)
 def test_force_gap_or_outside_span_has_zero_trust(self):
  a=self.imu();a=a[(a[:,0]<.4e9)|(a[:,0]>.6e9)];_,trust,_,s=gravity_directions(a,np.array([-.1,.2,.5,.7,1.1]));self.assertEqual(trust[0],0);self.assertEqual(trust[2],0);self.assertEqual(trust[-1],0)
 def test_invalid_config_and_frame_rejected(self):
  with self.assertRaises(ValueError):LooseConfig(gravity_sigma_rad=0)
  with self.assertRaises(ValueError):profile_translation(np.zeros((1,3)),np.array([.1]),np.ones((3,3)),np.zeros((2,3)))

if __name__=='__main__':unittest.main()
