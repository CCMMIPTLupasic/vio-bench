import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import gtsam as g
from scipy.spatial.transform import Rotation as R
from native_stereo_gyro import NativeStereoGyroGraph,native_stereo_factor
import test_gyro_bias_graph as base_tests
fixture=base_tests.fixture

class NativeTests(unittest.TestCase):
 def test_changing_bias_prefix_and_no_accel(self):
  with patch('test_gyro_bias_graph.GyroVisualGraph',NativeStereoGyroGraph):
   case=base_tests.GyroGraphTests('test_changing_bias_prefix_and_accelerometer_independence');result=unittest.TestResult();case.run(result)
   self.assertTrue(result.wasSuccessful(),result.errors+result.failures)

 def test_target_metric_seed_and_monocular_source_factor(self):
  with tempfile.TemporaryDirectory() as d:
   with patch('test_gyro_bias_graph.GyroVisualGraph',NativeStereoGyroGraph):graph,t,truth,bias,ingest=fixture(Path(d),duration=2.,source_precision=0)
   for n in range(2,len(t)+1):ingest(n)
   self.assertGreater(graph.summary['target_seeds'],0);self.assertEqual(graph.summary['source_seeds'],0)
   self.assertTrue(np.isfinite(graph.estimate.atPose3(graph.key('x',len(t)-1)).matrix()).all())

 def test_native_stereo_is_exact_correlated_inverse_depth_measurement(self):
  T=np.eye(4);T[:3,:3]=R.from_rotvec([.2,-.1,.15]).as_matrix();T[:3,3]=[.3,-.2,.1];B=np.eye(4);B[:3,:3]=R.from_rotvec([-.03,.01,.02]).as_matrix();B[:3,3]=[.09,0,-.01]
  P=np.array([.4,-.2,5.]);world=(T@B)[:3,:3]@P+(T@B)[:3,3];K=[180.,170.,100.,80.];uv=np.array([180*P[0]/P[2]+100,170*P[1]/P[2]+80]);observed=uv+[.08,-.05];rho=1/P[2]+.0001;weight=np.array([1/1.5**2,1/.9**2]);precision=40000.
  f=native_stereo_factor(1,2,K,B,observed,weight,rho,precision);v=g.Values();v.insert(1,g.Pose3(T));v.insertPoint3(2,world)
  expected=np.sum((uv-observed)**2*weight)+(1/P[2]-rho)**2*precision
  self.assertAlmostEqual(2*f.error(v),expected,places=9)
  linear=f.linearize(v);A,_=linear.jacobian();Rnoise=f.noiseModel().noise().R() if hasattr(f.noiseModel(),'noise') else None
  self.assertTrue(np.isfinite(A).all())
  # Linearized energy changes must match the actual factor gradient.
  eps=1e-6
  for key,dim in [(1,6),(2,3)]:
   gradients=[]
   for j in range(dim):
    errors=[]
    for sign in [-1,1]:
     q=g.Values(v);dx=np.zeros(dim);dx[j]=sign*eps
     if key==1:q.update(1,v.atPose3(1).retract(dx))
     else:q.erase(2);q.insertPoint3(2,world+dx)
     errors.append(f.error(q))
    gradients.append((errors[1]-errors[0])/(2*eps))
   Af,bf=linear.jacobian();offset=0 if key==1 else 6
   np.testing.assert_allclose(gradients,-Af[:,offset:offset+dim].T@bf,rtol=2e-5,atol=2e-6)

 def test_native_graph_recovers_bias_and_marginalizes(self):
  with tempfile.TemporaryDirectory() as d:
   with patch('test_gyro_bias_graph.GyroVisualGraph',NativeStereoGyroGraph):graph,t,truth,bias,ingest=fixture(Path(d),duration=5.)
   for n in range(2,len(t)+1):ingest(n);graph.emit_current(float(t[n-1]),output_frame='imu')
   pose=graph.estimate.atPose3(graph.key('x',len(t)-1));np.testing.assert_allclose(pose.translation(),truth[-1,:3,3],atol=.03)
   np.testing.assert_allclose(graph.estimate.atVector(graph.key('b',len(t)-1)),bias,atol=.0008)
   self.assertLess(np.degrees((R.from_matrix(pose.rotation().matrix()).inv()*R.from_matrix(truth[-1,:3,:3])).magnitude()),.15)
   self.assertFalse(graph.estimate.exists(graph.key('b',0)));self.assertGreater(graph.summary['marginalized_keys'],0);self.assertFalse(graph.summary['accelerometer_used']);graph.emitted.close()

if __name__=='__main__':unittest.main()
