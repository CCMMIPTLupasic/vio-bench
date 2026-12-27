import json,tempfile,unittest
from pathlib import Path
import numpy as np
import gtsam as g
from scipy.spatial.transform import Rotation as R
from heading_constraint_ba import HeadingConstraintBA,heading_residual
from gyro_bias_ba import GyroBiasBA


def backend(root,origin=0.,rates=None):
 t=np.arange(0,100.001,.005)+origin;w=np.zeros((len(t),3)) if rates is None else rates(t-origin)
 np.savetxt(root/'imu.csv',np.c_[t*1e9,w],delimiter=',')
 c=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(root/'imu.csv'),T_imu_cam=np.eye(4).tolist(),gyro_bias_rad_s=[0,0,0],time_offset_s=0.,max_gap_s=.03,gyro_density=.001,gyro_bias_sigma=.003,rotation_floor_rad=0.,noise=dict(gyro_bias_walk=.0003),gyro_mode='fixed',bias_available_after_s=origin+4.)
 (root/'cfg.json').write_text(json.dumps(c));b=HeadingConstraintBA(root/'cfg.json',[origin],root);b.observe(origin,np.eye(4));b.observe(origin+4,np.eye(4));return b


def apply(camera,step):return g.Pose3.Expmap(np.r_[step[3:],step[:3]]).matrix()@camera


class HeadingConstraintTests(unittest.TestCase):
 def test_right_rotation_and_camera_left_derivatives_with_tilt(self):
  a=R.from_rotvec([.1,-.3,.2]).as_matrix();target=R.from_rotvec([-.03,.15,.1]).as_matrix();forward=np.array([.1,.2,1.]);forward/=np.linalg.norm(forward);up=np.array([0.,-1.,0.]);e,J=heading_residual(a,target,forward,up)
  numeric=[]
  for i in range(3):
   v=np.eye(3)[i]*1e-6;numeric.append((heading_residual(a@R.from_rotvec(v).as_matrix(),target,forward,up)[0]-heading_residual(a@R.from_rotvec(-v).as_matrix(),target,forward,up)[0])/2e-6)
  np.testing.assert_allclose(J,numeric,rtol=2e-6,atol=1e-8)

 def test_long_history_detects_yaw_error_invisible_to_relative_window(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);b=backend(root);times=np.arange(78,80.1,.5);poses=np.tile(np.eye(4),(len(times),1,1));poses[:,:3,:3]=R.from_rotvec([0,.2,0]).as_matrix();n=6*(len(times)-1);S=np.eye(n)*1e5
   old=GyroBiasBA(root/'cfg.json',times,root);relative=old.solve(poses,times,1,S,np.zeros(n));np.testing.assert_allclose(relative,0,atol=1e-12)
   steps=b.solve(poses,times,1,S,np.zeros(n))
   for pose,step,t in zip(poses[1:],steps,times[1:]):
    body=np.linalg.inv(apply(pose,step));self.assertLess(abs(heading_residual(body[:3,:3],b.targets[float(t)],b.forward,b.axis)[0]),1e-10)
   self.assertGreater(np.linalg.norm(steps),.1);self.assertLess(b.summary['linear_constraint_error_rad'],1e-10)

 def test_heading_changes_translation_through_visual_cross_terms(self):
  translations=[]
  for coupled in [False,True]:
   with tempfile.TemporaryDirectory() as d:
    b=backend(Path(d));poses=np.tile(np.eye(4),(2,1,1));poses[1,:3,:3]=R.from_rotvec([.03,.15,.01]).as_matrix();S=np.eye(6)*1e4
    if coupled:
     v=np.array([1.,0,0,0,1.,0]);S+=1e4*np.outer(v,v)
    step=b.solve(poses,[4.,4.5],1,S,np.zeros(6))[0];body=np.linalg.inv(apply(poses[1],step));translations.append(np.linalg.norm(body[:3,3]));self.assertLess(abs(heading_residual(body[:3,:3],b.target(4.5),b.forward,b.axis)[0]),1e-10)
  self.assertLess(translations[0],1e-12);self.assertGreater(translations[1],.01)

 def test_future_and_repeated_ba_do_not_change_integrated_heading(self):
  with tempfile.TemporaryDirectory() as d:
   b=backend(Path(d),rates=lambda t:np.tile([.01,.02,-.01],(len(t),1)));poses=np.tile(np.eye(4),(2,1,1));S=np.eye(6)*1e4;first=b.solve(poses,[4.,5.],1,S,np.zeros(6));target=b.target(5.).copy();latest=b.latest;b.w[b.t>5]=1000;second=b.solve(poses,[4.,5.],1,S,np.zeros(6));np.testing.assert_allclose(first,second,atol=1e-12);np.testing.assert_array_equal(target,b.target(5.));self.assertEqual(latest,b.latest);self.assertLessEqual(latest,5.)

 def test_absolute_epoch_and_warmup_commit(self):
  outputs=[]
  for origin in [0.,1700000000.]:
   with tempfile.TemporaryDirectory() as d:
    b=backend(Path(d),origin,rates=lambda t:np.tile([.01,.02,-.01],(len(t),1)));self.assertFalse(b.active(origin+4.));self.assertTrue(b.active(origin+4.5));outputs.append(b.target(origin+4.5));self.assertEqual(b.anchor_time,origin+4.)
  np.testing.assert_allclose(*outputs,atol=1e-12)

 def test_heading_camera_left_derivative_with_metric_extrinsic(self):
  from imu_factor_reference import camera_left_to_body_right_jacobian
  Tbc=np.eye(4);Tbc[:3,:3]=R.from_rotvec([.2,-.1,.07]).as_matrix();Tbc[:3,3]=[.1,-.03,.04];Tcb=np.linalg.inv(Tbc);camera=np.eye(4);camera[:3,:3]=R.from_rotvec([.15,.22,-.03]).as_matrix();camera[:3,3]=[1.,2.,3.];body=np.linalg.inv(camera)@Tcb;forward=Tbc[:3,2];axis=np.array([0.,-1.,0.]);target=np.eye(3)
  _,J=heading_residual(body[:3,:3],target,forward,axis);expected=np.r_[J,np.zeros(3)]@camera_left_to_body_right_jacobian(Tcb);numerical=[]
  for i in range(6):
   delta=np.eye(6)[i]*1e-6;values=[]
   for sign in [-1,1]:
    body2=np.linalg.inv(apply(camera,sign*delta))@Tcb;values.append(heading_residual(body2[:3,:3],target,forward,axis)[0])
   numerical.append((values[1]-values[0])/2e-6)
  np.testing.assert_allclose(expected,numerical,atol=1e-8,rtol=2e-6)

 def test_yaw_translation_correction_preserves_visual_proposal_residual_attitude(self):
  from scipy.linalg import cho_factor,cho_solve
  outcomes=[]
  for subspace in ['full','yaw_translation']:
   with tempfile.TemporaryDirectory() as d:
    b=backend(Path(d));b.update_subspace=subspace;poses=np.tile(np.eye(4),(2,1,1));poses[1,:3,:3]=R.from_rotvec([.04,.2,-.01]).as_matrix();S=np.eye(6)*1e4;S[3,4]=S[4,3]=8500;S[0,4]=S[4,0]=2000;y=np.array([0.,0.,0.,100.,-100.,20.]);H=S+np.diag(100.+1e-4*np.diag(S));v=cho_solve(cho_factor(H,lower=True),y);visualbody=np.linalg.inv(apply(poses[1],v));e,_=heading_residual(visualbody[:3,:3],b.target(4.5),b.forward,b.axis);expected=R.from_rotvec(-e*b.axis).as_matrix()@visualbody[:3,:3]
    step=b.solve(poses,[4.,4.5],1,S,y)[0];actual=np.linalg.inv(apply(poses[1],step));outcomes.append((R.from_matrix(expected).inv()*R.from_matrix(actual[:3,:3])).magnitude());self.assertLess(abs(heading_residual(actual[:3,:3],b.target(4.5),b.forward,b.axis)[0]),1e-10)
  self.assertGreater(outcomes[0],.01);self.assertLess(outcomes[1],1e-10)

 def test_degenerate_axis_is_rejected(self):
  with self.assertRaises(ValueError):heading_residual(np.eye(3),np.eye(3),np.array([0.,0.,1.]),np.array([0.,0.,1.]))

if __name__=='__main__':unittest.main()
