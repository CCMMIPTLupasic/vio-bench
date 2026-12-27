"""CPU geometry/image contracts; no neural inference or trajectory claim."""
import tempfile,unittest,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from track_image_refine import RefineConfig,refine_pair,project_camera,propagate_body,ImageTrackRefiner
from imu_factor_reference import BodyState,PreintegratedIMU,residual
from graph_vio import GraphVIO

class ImageContracts(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(7);self.a=cv2.GaussianBlur(rng.integers(0,256,(180,240),dtype=np.uint8),(3,3),0)
  self.b=cv2.warpAffine(self.a,np.array([[1.,0,6],[0,1,-3]]),(240,180))
  x,y=np.meshgrid(np.arange(60,185,25),np.arange(60,135,25));self.p=np.c_[x.ravel(),y.ravel()].astype(float);self.true=self.p+[6,-3]
 def test_recovers_image_measured_coordinate_not_seed(self):
  raw=self.true+[3,1];hint=self.true+[.6,-.3];before=raw.copy();out,d=refine_pair(self.a,self.b,self.p,raw,hint)
  self.assertGreater(d['accepted'].mean(),.9);self.assertLess(np.max(np.linalg.norm(out[d['accepted']]-self.true[d['accepted']],axis=1)),.08)
  self.assertGreater(np.linalg.norm(out[d['accepted']]-hint[d['accepted']],axis=1).mean(),.4)
  np.testing.assert_array_equal(raw,before)
 def test_good_raw_track_stays_exact(self):
  raw=self.true+.000000000123;out,d=refine_pair(self.a,self.b,self.p,raw,self.true+[2,0]);self.assertFalse(d['accepted'].any());np.testing.assert_array_equal(out,raw)
 def test_bad_prediction_cannot_invent_visual_evidence(self):
  blank=np.full_like(self.b,127);raw=self.true+[2,1];out,d=refine_pair(self.a,blank,self.p,raw,self.true);self.assertFalse(d['accepted'].any());np.testing.assert_array_equal(out,raw)
 def test_textureless_source_falls_back(self):
  raw=self.true+[2,1];out,d=refine_pair(np.zeros_like(self.a),self.b,self.p,raw,self.true);np.testing.assert_array_equal(out,raw);self.assertTrue(np.all(d['reason']=='no_texture'))
 def test_nan_far_and_border_seeds_preserve_raw(self):
  hint=self.true.copy();hint[::3]=np.nan;hint[1::3]+=100;hint[2::3]=[0,0];raw=self.true+[2,1];out,d=refine_pair(self.a,self.b,self.p,raw,hint);self.assertFalse(d['accepted'].any());np.testing.assert_array_equal(out,raw)
 def test_occluded_random_target_falls_back(self):
  b=np.random.default_rng(3).integers(0,256,self.b.shape,dtype=np.uint8);raw=self.true+[2,1];out,d=refine_pair(self.a,b,self.p,raw,self.true);self.assertFalse(d['accepted'].any());np.testing.assert_array_equal(out,raw)
 def test_cache_freezes_iteration_objective_and_keeps_provenance(self):
  n=len(self.p);raw=self.true+[3,1];hint=self.true+.3
  with tempfile.TemporaryDirectory() as td:
   r=ImageTrackRefiner(lambda k:self.a if k==0 else self.b,td);args=(self.p,raw,hint,np.zeros(n,int),np.ones(n,int),np.arange(n),np.ones(n,bool),10)
   out=r.refine(*args);count=r.summary['accepted'];args2=list(args);args2[2]=hint+20;out2=r.refine(*args2)
   np.testing.assert_array_equal(out,out2);self.assertEqual(count,r.summary['accepted']);self.assertGreater(count,0)
   d=json.loads((Path(td)/'prediction-000010.json').read_text());self.assertEqual(d['observations'],n);self.assertEqual(len(d['accepted']),count);self.assertIn('raw',d['accepted'][0]);self.assertIn('candidate',d['accepted'][0]);self.assertIn('predicted',d['accepted'][0]);self.assertEqual(sum(d['reasons'].values()),n)
 def test_old_factor_or_zero_weight_ineligible_stays_raw(self):
  n=len(self.p);raw=self.true+[3,1]
  with tempfile.TemporaryDirectory() as td:
   r=ImageTrackRefiner(lambda k:(_ for _ in ()).throw(AssertionError('Should not read')),td)
   out=r.refine(self.p,raw,self.true,np.zeros(n,int),np.ones(n,int),np.arange(n),np.zeros(n,bool),1);np.testing.assert_array_equal(out,raw)
 def test_cache_bound_and_revision_reset(self):
  with tempfile.TemporaryDirectory() as td:
   r=ImageTrackRefiner(lambda k:self.a,td,RefineConfig(image_cache_frames=2))
   for k in range(5):r.image(k)
   self.assertEqual(list(r.images),[3,4])
 def test_invalid_inputs_and_config_fail(self):
  with self.assertRaises(ValueError):RefineConfig(max_fb_px=-1)
  with self.assertRaises(ValueError):RefineConfig(min_ncc_gain=float('nan'))
  with self.assertRaises(ValueError):refine_pair(self.a.astype(float),self.b,self.p,self.true,self.true)

class GeometryContracts(unittest.TestCase):
 def measurement(self,dt=.1):
  return PreintegratedIMU(dt,np.eye(3),np.array([.02,0,.5*9.80665*dt*dt]),np.array([.1,0,9.80665*dt]),np.zeros(6),np.zeros((9,6)),np.eye(15))
 def test_projection_extrinsics_sign_and_depth(self):
  K=np.array([200,220,120,90]);xy=np.array([[140.,100.],[100,70]]);rho=np.array([.25,.5]);T=np.eye(4);T[:3,:3]=Rotation.from_euler('y',.1).as_matrix();T[:3,3]=[.2,-.1,.05]
  X=np.c_[(xy-K[2:])/K[:2],np.ones(2)]/rho[:,None];Y=X@T[:3,:3].T+T[:3,3];expected=Y[:,:2]/Y[:,2:]*K[:2]+K[2:]
  np.testing.assert_allclose(project_camera(T,xy,rho,K,K),expected)
  T[2,3]=-100;self.assertTrue(np.isnan(project_camera(T,xy,rho,K,K)).all())
 def test_propagation_matches_full_imu_factor_and_preserves_state(self):
  R=Rotation.from_euler('xyz',[.1,-.2,.3]).as_matrix();first=BodyState(R,np.array([1.,2,3]),np.array([.4,.2,0]),np.zeros(6));g=np.array([0.,0,-9.80665]);m=self.measurement();p=first.p.copy()
  second=propagate_body(first,g,m);np.testing.assert_allclose(residual(first,second,g,m,whiten=False),np.zeros(15),atol=1e-14);np.testing.assert_array_equal(first.p,p)
 def test_graph_prediction_uses_accepted_past_not_future_visual_pose(self):
  graph=GraphVIO.__new__(GraphVIO);graph.key=lambda kind,k:(kind,k);graph.failed=False;graph.created=1;graph.times=np.array([0.,.1]);graph.Tbc=np.eye(4);m=self.measurement();graph.stream=SimpleNamespace(integrate=lambda *args:m)
  class Values:
   def exists(self,key):return key in [('g',0),('x',0),('v',0),('b',0)]
   def atVector(self,key):return {('g',0):np.array([0,0,-9.80665]),('v',0):np.array([1.,0,0]),('b',0):np.zeros(6)}[key]
   def atPose3(self,key):return SimpleNamespace(rotation=lambda:SimpleNamespace(matrix=lambda:np.eye(3)),translation=lambda:np.zeros(3))
  graph.estimate=Values();raw=np.tile(np.eye(4),(2,1,1));raw[1,0,3]=1000.;before=raw.copy();pred,valid=graph.predicted_cameras(raw)
  self.assertTrue(valid.all());self.assertAlmostEqual(pred[1,0,3],-.12);np.testing.assert_array_equal(raw,before)
  graph.stream=SimpleNamespace(integrate=lambda *args:(_ for _ in ()).throw(ValueError('gap')));_,valid=graph.predicted_cameras(raw);self.assertFalse(valid[1])

class TensorFrontendContracts(unittest.TestCase):
 def fixture(self,td):
  import torch
  case=ImageContracts();case.setUp();n=len(case.p);slam=SimpleNamespace(n=2,local_window=[0,1],M=n,P=1,counter=2,frontend_prediction_frame=2,graph_imu=None)
  slam.rotation_imu=SimpleNamespace(t=np.array([0.,.1]),gyro=SimpleNamespace(relative=lambda *args:np.eye(3)))
  slam.poses_=torch.zeros((2,7));slam.poses_[:,6]=1;slam.patches_=torch.zeros((2,n,3,1,1));slam.patches_[:,:,:2,0,0]=torch.tensor(np.stack([case.p,case.true]),dtype=torch.float32);slam.patches_[:,:,2]=1
  slam.intrinsics_=torch.tensor([[200.,200.,120.,90.]]*2);slam.frontend_query_valid=torch.ones((2,n),dtype=torch.bool)
  q=torch.tensor(np.c_[np.zeros(n),case.p],dtype=torch.float32)[None]
  tracks=torch.tensor(np.stack([case.p,case.true+[3,1]]),dtype=torch.float32)[None];vis=torch.ones((1,2,n))
  r=ImageTrackRefiner(lambda k:case.a if k==0 else case.b,td);return case,slam,q,tracks,vis,r
 def test_actual_torch_adapter_keeps_raw_and_returns_visual_measurement(self):
  import torch
  with tempfile.TemporaryDirectory() as td:
   case,slam,q,tracks,vis,r=self.fixture(td);raw=tracks.clone();before=q.clone();out=r.refine_tracks(slam,q,tracks,vis)
   self.assertEqual(out.shape,tracks.shape);self.assertEqual(out.device.type,'cpu');self.assertGreater(r.summary['accepted'],0)
   torch.testing.assert_close(tracks,raw,rtol=0,atol=0);torch.testing.assert_close(q,before,rtol=0,atol=0)
   np.testing.assert_array_equal(out[0,0].numpy(),case.p.astype(np.float32));good=np.linalg.norm(out[0,1].numpy()-case.true,axis=1)<.1;self.assertGreater(good.mean(),.9)
 def test_installed_cached_frontend_returns_refined_tracks_preserving_cache(self):
  import torch
  from frontends import install_tracker
  with tempfile.TemporaryDirectory() as td:
   case,slam,q,tracks,vis,r=self.fixture(td);root=Path(td);(root/'mav0/cam0').mkdir(parents=True);(root/'intrinsics.yaml').write_text('synthetic');(root/'mav0/cam0/data.csv').write_text('synthetic')
   args=SimpleNamespace(asl=td,stride=1,patches=slam.M,max_frames=2,t_max=None,seed=0,initial_depth_seed=0,tracker='cached')
   LV=SimpleNamespace(LEAPVO=type('LEAPVO',(),{}));install_tracker(LV,args,torch)
   cache=dict(queries=q.numpy().copy(),tracks=tracks.numpy().copy(),visibility=vis.numpy().copy());raw=cache['tracks'].copy()
   slam.frontend_track_input=SimpleNamespace(load=lambda fid:cache);slam.frontend_stats=dict(cache_reads=0);slam.image_track_refiner=r
   measured,visibility,_=LV.LEAPVO._compute_sparse_tracks(slam,torch.zeros((1,2,3,*case.a.shape)),q)
   self.assertGreater(r.summary['accepted'],0);self.assertEqual(slam.frontend_stats['cache_reads'],1);np.testing.assert_array_equal(cache['tracks'],raw);np.testing.assert_array_equal(visibility.numpy(),vis.numpy())
   self.assertGreater(float(torch.linalg.norm(measured-tracks)),1.)
 def test_padded_startup_frames_are_not_real_measurements(self):
  import torch
  with tempfile.TemporaryDirectory() as td:
   case,slam,q,tracks,vis,r=self.fixture(td);padded=torch.cat([tracks,tracks[:,-1:].repeat(1,10,1,1)],dim=1);visibility=vis[:,-1:].repeat(1,12,1);raw=padded.clone()
   # Same zero intrinsics/unused pose slots as real LEAP startup buffers.
   slam.intrinsics_=torch.cat([slam.intrinsics_,torch.zeros((10,4))]);slam.poses_=torch.cat([slam.poses_,torch.zeros((10,7))]);slam.patches_=torch.cat([slam.patches_,torch.zeros((10,slam.M,3,1,1))])
   def load(k):
    if k not in [0,1]:raise AssertionError('Padded frame has no real image')
    return case.a if k==0 else case.b
   r.loader=load;out=r.refine_tracks(slam,q,padded,visibility)
   self.assertGreater(r.summary['accepted'],0);torch.testing.assert_close(out[:,2:],raw[:,2:],rtol=0,atol=0);torch.testing.assert_close(padded,raw,rtol=0,atol=0)
   self.assertTrue(all(row['target']<2 and row['source']<2 for row in r.rows))
 def test_existing_graph_measurement_is_reused_without_reediting(self):
  with tempfile.TemporaryDirectory() as td:
   case,slam,q,tracks,vis,r=self.fixture(td);n=len(case.p)
   cameras=np.tile(np.eye(4),(2,1,1));accepted={(k,1):case.true[k]+[.1,0] for k in range(n)}
   slam.graph_imu=SimpleNamespace(gyro=slam.rotation_imu.gyro,seen=set(accepted),measurements=accepted,predicted_cameras=lambda x:(cameras,np.ones(2,bool)))
   r.loader=lambda k:(_ for _ in ()).throw(AssertionError('Frozen factors cannot be remeasured'))
   out=r.refine_tracks(slam,q,tracks,vis);np.testing.assert_allclose(out[0,1].numpy(),case.true+[.1,0],atol=1e-5);self.assertEqual(r.summary['accepted'],0)
 def test_invalid_visibility_does_not_create_observation(self):
  with tempfile.TemporaryDirectory() as td:
   case,slam,q,tracks,vis,r=self.fixture(td);vis[:]=0;r.loader=lambda k:(_ for _ in ()).throw(AssertionError('Invisible point'))
   out=r.refine_tracks(slam,q,tracks,vis);np.testing.assert_array_equal(out.numpy(),tracks.numpy())

if __name__=='__main__':unittest.main()
