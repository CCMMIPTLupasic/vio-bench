import json,tempfile,unittest
from pathlib import Path
import numpy as np
import gtsam as g
from scipy.spatial.transform import Rotation as R
from gyro_bias_ba import GyroBiasBA
from gyro_bias_graph import pose_gyro_factor


def fixture(root,mode='estimate'):
 ti=np.arange(0,8.001,.0025);true=np.c_[.02*np.sin(2*ti),.015*np.cos(1.3*ti),.03+.02*np.sin(.7*ti)];true[ti<4]=0;bias=np.array([.001,-.002,.0005]);np.savetxt(root/'imu.csv',np.c_[ti*1e9,true+bias],delimiter=',')
 Tbc=np.eye(4);Tbc[:3,:3]=R.from_rotvec([-.03,.04,.05]).as_matrix();Tbc[:3,3]=[.09,-.01,.02]
 cfg=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(root/'imu.csv'),T_imu_cam=Tbc.tolist(),gyro_bias_rad_s=[0,0,0],time_offset_s=0,max_gap_s=.03,gyro_density=.0002,gyro_bias_sigma=.01,rotation_floor_rad=0,noise=dict(gyro_bias_walk=.0003),gyro_mode=mode,bias_available_after_s=4)
 (root/'cfg.json').write_text(json.dumps(cfg));backend=GyroBiasBA(root/'cfg.json',[],root);times=np.arange(4.,6.401,.2);rot=g.Rot3();rotations=[];index=0
 for t in times:
  while ti[index]<t-1e-9:rot=rot.compose(g.Rot3.Expmap(true[index]*.0025));index+=1
  rotations.append(rot.matrix())
 Twb=np.tile(np.eye(4),(len(times),1,1));Twb[:,:3,:3]=rotations;Twb[:,:3,3]=np.c_[.2*(times-4),.03*np.sin(times-4),.01*(times-4)];return backend,times,np.linalg.inv(Twb@Tbc),bias

def retract(cameras,delta):
 out=cameras.copy()
 for i,d in enumerate(delta,1):out[i]=g.Pose3.Expmap(np.r_[d[3:],d[:3]]).matrix()@out[i]
 return out

class SchurGyroTests(unittest.TestCase):
 def test_joint_pose_bias_recovers_known_bias_in_noncommuting_motion(self):
  with tempfile.TemporaryDirectory() as d:
   backend,t,truth,bias=fixture(Path(d));current=truth.copy();perturb=np.tile([.001,-.002,.001,.0005,-.001,.0003],(len(t)-1,1));current=retract(current,perturb);S=np.diag(np.tile([1e4]*3+[1e6]*3,len(t)-1));variances=[]
   for _ in range(8):
    residual=np.array([np.r_[g.Pose3.Logmap(g.Pose3(a@np.linalg.inv(b)))[3:],g.Pose3.Logmap(g.Pose3(a@np.linalg.inv(b)))[:3]] for a,b in zip(current[1:],truth[1:])]).ravel();step=backend.solve(current,t,1,S,-S@residual);current=retract(current,step);variances.append(backend.prior_variance);self.assertLessEqual(backend.summary['energy_after'],backend.summary['energy_before']+1e-8)
   np.testing.assert_allclose(backend.bias,bias,atol=.0002);self.assertTrue(all(v==variances[0] for v in variances));self.assertFalse(backend.summary['full_marginalization']);self.assertFalse(backend.summary['accelerometer_used']);self.assertIsNotNone(backend.summary['bias_sigma_rad_s']);self.assertLess(backend.summary['max_gyro_time_used_s'],t[-1]+1e-9)

 def test_camera_left_body_right_native_gradient_with_shared_bias_key(self):
  with tempfile.TemporaryDirectory() as d:
   backend,t,cameras,bias=fixture(Path(d));pam,_=backend.stream.preintegrate(t[0],t[1],backend.bias0);f=pose_gyro_factor(0,1,pam,rotation_floor_rad=0,bias_index=0);v=g.Values();v.insert(g.symbol('b',0),np.array([.0002,-.0003,.0001]))
   for i in [0,1]:v.insert(g.symbol('x',i),g.Pose3(np.linalg.inv(cameras[i])@backend.Tcb))
   lin=f.linearize(v);A,b=lin.jacobian();offset=0;gradient={}
   for key in lin.keys():
    isb=g.Symbol(key).chr()==ord('b');width=3 if isb else 6;J=A[:,offset:offset+width];offset+=width
    if key in [g.symbol('x',1),g.symbol('b',0)]:gradient[key]=-(J if isb else J@backend.bridge).T@b
   for key,expected in gradient.items():
    numerical=[]
    for j in range(len(expected)):
     costs=[]
     for sign in [-1,1]:
      q=g.Values(v);delta=np.zeros(len(expected));delta[j]=sign*1e-6
      if len(expected)==3:q.update(key,v.atVector(key)+delta)
      else:
       camera=g.Pose3.Expmap(np.r_[delta[3:],delta[:3]]).matrix()@cameras[1];q.update(key,g.Pose3(np.linalg.inv(camera)@backend.Tcb))
      costs.append(f.error(q))
     numerical.append((costs[1]-costs[0])/2e-6)
    np.testing.assert_allclose(numerical,expected,rtol=2e-5,atol=2e-5)

 def test_future_gyro_and_repeated_windows_do_not_add_information(self):
  with tempfile.TemporaryDirectory() as d:
   backend,t,cameras,bias=fixture(Path(d));n=6*(len(t)-1);S=np.eye(n)*1e5;first=backend.solve(cameras,t,1,S,np.zeros(n));variance=backend.prior_variance;backend.bias=backend.bias0.copy();backend.stream.w[backend.stream.t>t[-1]]=1000;second=backend.solve(cameras,t,1,S,np.zeros(n));np.testing.assert_allclose(first,second,atol=1e-12);self.assertEqual(backend.prior_variance,variance);self.assertEqual(variance,backend.sigma0**2)

 def test_fixed_bias_and_visual_controls(self):
  with tempfile.TemporaryDirectory() as d:
   backend,t,cameras,bias=fixture(Path(d),'fixed');n=6*(len(t)-1);backend.solve(cameras,t,1,np.eye(n)*1e5,np.zeros(n));np.testing.assert_array_equal(backend.bias,backend.bias0);self.assertFalse(backend.summary['bias_estimated'])
  with tempfile.TemporaryDirectory() as d:
   backend,t,cameras,bias=fixture(Path(d),'visual');self.assertFalse(backend.active(100));self.assertEqual(backend.steps,0)

if __name__=='__main__':unittest.main()
