import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from graph_vio import projected_residual,GraphVIO,metric_anchor_seed

class GeometryTests(unittest.TestCase):
 def test_target_seed_uses_source_camera_z_and_preserves_source_measurement(self):
  T=np.eye(4);T[:3,:3]=Rotation.from_rotvec([0,.2,0]).as_matrix();T[:3,3]=[.2,-.1,2.]
  K=np.array([100.,100.,50.,50.]);xy=np.array([60.,70.]);X=T[:3,:3]@np.array([.4,.8,4.])+T[:3,3]
  rho,origin=metric_anchor_seed(0.,0.,T,K,xy,.25,6400.)
  self.assertAlmostEqual(rho,1/X[2]);self.assertEqual(origin,'target')
  self.assertEqual(metric_anchor_seed(.3,100.,T,K,xy,.25,6400.),(.3,'source'))
  self.assertEqual(metric_anchor_seed(0.,0.,T,K,xy,.25,0.),(None,None))
  T[:3,3]=[0,0,-10.]
  self.assertEqual(metric_anchor_seed(0.,0.,T,K,xy,.25,6400.),(None,None))

 def test_internal_depth_and_increasing_step_are_rejected(self):
  import gtsam
  backend=GraphVIO.__new__(GraphVIO);backend.g=gtsam
  v=gtsam.Values();v.insert(gtsam.symbol('d',0),np.array([40.]))
  self.assertEqual(backend.check_estimate(v),[40.,40.])
  v.update(gtsam.symbol('d',0),np.array([100.]))
  with self.assertRaises(FloatingPointError):backend.check_estimate(v)
  backend.smoother=SimpleNamespace(update=lambda *args:None,getISAM2Result=lambda:SimpleNamespace(getErrorBefore=lambda:1.,getErrorAfter=lambda:2.))
  with self.assertRaisesRegex(FloatingPointError,'objective'):backend.checked_update()

 def test_behind_camera_extension_has_consistent_derivatives(self):
  Ti=np.eye(4);Tj=np.eye(4);Tj[2,3]=5.;Tbc=np.eye(4);ray=np.array([.1,.2,1.]);K=np.array([100.,100.,50.,50.]);xy=np.array([60.,70.]);ell=np.log(.25);eps=1e-6
  for observed in [None,.25]:
   _,_,_,J=projected_residual(Ti,Tj,Tbc,ray,ell,K,xy,observed)
   a=projected_residual(Ti,Tj,Tbc,ray,ell+eps,K,xy,observed)[0];b=projected_residual(Ti,Tj,Tbc,ray,ell-eps,K,xy,observed)[0]
   np.testing.assert_allclose((a-b)/(2*eps),J[:,0],rtol=1e-6,atol=1e-5)

 def test_incremental_objective_guard_has_small_relative_band_and_rejects_nan(self):
  import gtsam
  backend=GraphVIO.__new__(GraphVIO);backend.g=gtsam;backend.summary=dict(checked_steps=0,small_increase_steps=0,max_relative_increase=0.)
  after=[2000.005]
  backend.smoother=SimpleNamespace(update=lambda *args:None,getISAM2Result=lambda:SimpleNamespace(getErrorBefore=lambda:2000.,getErrorAfter=lambda:after[0]),calculateEstimate=lambda:gtsam.Values())
  backend.checked_update();self.assertEqual(backend.summary['small_increase_steps'],1)
  self.assertAlmostEqual(backend.summary['max_relative_increase'],2.5e-6)
  for bad in [2000.1,float('nan'),float('inf')]:
   after[0]=bad
   with self.assertRaises(FloatingPointError):backend.checked_update()

 def test_anchored_bearing_analytic_right_pose_and_logdepth_jacobians(self):
  import gtsam
  Ti=gtsam.Pose3(gtsam.Rot3.Expmap([.1,-.2,.05]),np.array([.3,-.1,.2]));Tj=gtsam.Pose3(gtsam.Rot3.Expmap([-.04,.08,-.12]),np.array([-.2,.4,.1]))
  Tbc=np.eye(4);Tbc[:3,:3]=Rotation.from_rotvec([.02,-.03,.01]).as_matrix();Tbc[:3,3]=[.1,-.05,.03]
  ray=np.array([.1,-.2,1.]);ell=np.log(.25);K=np.array([90.,95.,31.,24.]);xy=np.array([40.,25.]);eps=1e-6
  for observed in [None,.3]:
   r,A,B,C=projected_residual(Ti.matrix(),Tj.matrix(),Tbc,ray,ell,K,xy,observed)
   for which,J in [('i',A),('j',B),('s',C)]:
    for k in range(J.shape[1]):
     ys=[]
     for sign in [-1,1]:
      dx=np.zeros(6);dx[k if which!='s' else 0]=sign*eps
      ys.append(projected_residual(Ti.retract(dx).matrix() if which=='i' else Ti.matrix(),Tj.retract(dx).matrix() if which=='j' else Tj.matrix(),Tbc,ray,ell+sign*eps if which=='s' else ell,K,xy,observed)[0])
     np.testing.assert_allclose((ys[1]-ys[0])/(2*eps),J[:,k],rtol=1e-6,atol=1e-6)

 def test_joint_states_and_true_fixedlag_on_metric_constant_velocity(self):
  import torch
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);t=np.arange(0,3.01,.1);ti=np.arange(-.01,3.021,.01);imu=np.c_[ti*1e9,np.zeros((len(ti),3)),np.zeros((len(ti),2)),np.full(len(ti),9.80665)];np.savetxt(root/'imu.csv',imu,delimiter=',')
   cfg=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(root/'imu.csv'),T_imu_cam=np.eye(4).tolist(),gyro_bias_rad_s=[0,0,0],accel_bias_m_s2=[0,0,0],time_offset_s=0,max_gap_s=.02,gyro_density=.005,gyro_bias_sigma=.003,rotation_floor_rad=.003,noise=dict(accel_density=.05,gyro_density=.005,accel_bias_walk=.003,gyro_bias_walk=.0003),initial_specific_force=[0,0,9.80665],lag_s=.65)
   (root/'cfg.json').write_text(json.dumps(cfg));backend=GraphVIO(root/'cfg.json',t,root)
   M=4;uv=np.array([[30,30],[70,30],[30,70],[70,70]],float);K=np.tile([100.,100.,50.,50.],(len(t),1));patch=np.tile(np.c_[uv,np.full(M,.25)],(len(t),1));rho=np.full(len(t)*M,.25);w=np.full(len(rho),6400.)
   depth=SimpleNamespace(sample=lambda dst,xy:(np.full(len(dst),.25),np.full(len(dst),6400.),np.ones(len(dst),bool)))
   slam=SimpleNamespace(dprior_=torch.tensor(rho),dprior_w_=torch.tensor(w),tracked_depth=depth)
   for n in range(2,len(t)+1):
    Tcw=np.tile(np.eye(4),(n,1,1));Tcw[:,0,3]=-.2*t[:n];src=[];dst=[];pid=[];xy=[]
    for i in range(max(0,n-4),n-1):
     for k in range(M):src.append(i);dst.append(n-1);pid.append(i*M+k);xy.append(uv[k]+[-100*.2*(t[n-1]-t[i])/4,0])
    backend.ingest(Tcw,patch,K,np.array(xy),np.ones((len(xy),2)),np.array(src),np.array(dst),np.array(pid),slam)
   T=backend.estimate.atPose3(backend.key('x',len(t)-1)).matrix()
   self.assertAlmostEqual(T[0,3],.2*t[-1],delta=.015)
   self.assertFalse(backend.estimate.exists(backend.key('x',0)))
   self.assertTrue(backend.estimate.exists(backend.key('g',0)))
   self.assertGreater(backend.summary['marginalized_keys'],0);self.assertGreater(backend.summary['imu_factors'],10)
   covariance=backend.smoother.getISAM2().marginalCovariance(backend.key('x',len(t)-1));self.assertTrue(np.isfinite(covariance).all())

if __name__=='__main__':unittest.main()
