"""CPU tests: actual geometry and pinned LEAP lifecycle, no scene-quality claim."""
import ast
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from fast_front import (FastConfig,GyroIntervals,RefreshSchedule,TrackBank,camera_matrix,
                        metric_pose,pose_matrix,pose_vector,rotated_pixels,track_pair)

ROOT=Path(__file__).resolve().parents[2]


class Geometry(unittest.TestCase):
    def setUp(self):self.K=camera_matrix([220,220,160,120]);self.config=FastConfig();self.rng=np.random.default_rng(7)

    def test_gyro_direction_camera_extrinsics_and_bias(self):
        t=np.arange(0,4.001,.01);bias=np.array([.003,-.002,.004]);w=np.tile(bias,(len(t),1));w[t>2,1]+=.2
        C=Rotation.from_euler('xyz',[.2,-.4,.1]).as_matrix();g=GyroIntervals(t,w,C)
        np.testing.assert_allclose(g.bias,bias,atol=1e-14)
        expected=C@Rotation.from_rotvec([0,-.2*.5,0]).as_matrix()@C.T
        np.testing.assert_allclose(g.relative(2.5,3.),expected,atol=1e-10)
        self.assertIsNone(g.relative(1.9,2.1))

    def test_gyro_does_not_read_future_measurement_values(self):
        t=np.arange(0,1.001,.01);w=self.rng.normal(size=(len(t),3));end=.555
        a=GyroIntervals(t,w,np.eye(3),bias_seconds=0)
        other=w.copy();other[t>end]=1e5
        b=GyroIntervals(t,other,np.eye(3),bias_seconds=0)
        np.testing.assert_array_equal(a.relative(.123,end),b.relative(.123,end))

    def test_gyro_rejects_gaps_bad_order_and_unbracketed_intervals(self):
        t=np.array([0.,.01,.5,.51]);g=GyroIntervals(t,np.zeros((4,3)),np.eye(3),bias_seconds=0)
        with self.assertRaises(ValueError):g.relative(.005,.505)
        with self.assertRaises(ValueError):g.relative(-.01,.01)
        with self.assertRaises(ValueError):GyroIntervals([0,0],np.zeros((2,3)),np.eye(3),bias_seconds=0)

    def test_pose_composition_and_camera_body_output(self):
        a=np.eye(4);a[:3,:3]=Rotation.from_euler('xyz',[.1,.2,-.3]).as_matrix();a[:3,3]=[1,2,3]
        b=np.eye(4);b[:3,:3]=Rotation.from_euler('xyz',[-.2,.4,.1]).as_matrix();b[:3,3]=[-.1,.2,.1]
        np.testing.assert_allclose(pose_matrix(pose_vector(b@a)),b@a,atol=1e-12)
        world=np.array([3.,1.,8.,1.]);np.testing.assert_allclose((b@a)@world,b@(a@world),atol=1e-12)

    def test_klt_rotation_prediction_and_translation(self):
        image=cv2.GaussianBlur(self.rng.integers(0,256,(240,320),dtype=np.uint8),(3,3),0)
        x,y=np.meshgrid(np.linspace(40,280,9),np.linspace(40,200,7));xy=np.c_[x.ravel(),y.ravel()].astype(np.float32)
        R=Rotation.from_euler('z',1.5,degrees=True).as_matrix();H=self.K@R@np.linalg.inv(self.K)
        translation=np.eye(3);translation[:2,2]=[2.,-1.];H=translation@H
        current=cv2.warpPerspective(image,H,(320,240))
        q,valid=track_pair(image,current,xy,self.K,R,self.config)
        true=np.c_[xy,np.ones(len(xy))]@H.T;true=true[:,:2]/true[:,2:]
        # Rotated random texture is not a perfect translation patch: require
        # usable support and accurate retained tracks, not universal visibility.
        self.assertGreater(valid.mean(),.6);self.assertLess(np.median(np.linalg.norm(q[valid]-true[valid],axis=1)),.15)

    def test_flat_image_tracks_are_invalid(self):
        image=np.zeros((240,320),np.uint8);xy=np.array([[50,50],[100,100]],np.float32)
        _,valid=track_pair(image,image,xy,self.K,np.eye(3),self.config)
        self.assertFalse(valid.any())

    def test_metric_pnp_recovers_translation_with_outliers_and_wrong_rotation_seed(self):
        xy=self.rng.uniform([30,25],[290,215],(100,2));rho=1/self.rng.uniform(3,8,100)
        xyz=(np.c_[xy,np.ones(len(xy))]@np.linalg.inv(self.K).T)/rho[:,None]
        truth=np.eye(4);truth[:3,:3]=Rotation.from_euler('xyz',[.02,-.04,.01]).as_matrix();truth[:3,3]=[.12,-.03,.04]
        q=(xyz@truth[:3,:3].T+truth[:3,3])@self.K.T;q=q[:,:2]/q[:,2:]
        q+=self.rng.normal(scale=.1,size=q.shape);q[:25]=self.rng.uniform([0,0],[320,240],(25,2))
        guess=np.eye(4);guess[:3,:3]=Rotation.from_euler('y',25,degrees=True).as_matrix()
        T,report=metric_pose(xy,rho,q,np.ones(100,bool),self.K,guess,(240,320),self.config,5)
        self.assertTrue(report['ok'],report);self.assertLess(np.linalg.norm(T[:3,3]-truth[:3,3]),.01)
        self.assertLess(Rotation.from_matrix(T[:3,:3]@truth[:3,:3].T).magnitude(),.002)

    def test_pnp_fails_closed_without_metric_depth_support(self):
        T,r=metric_pose(np.ones((15,2)),np.zeros(15),np.ones((15,2)),np.ones(15,bool),self.K,np.eye(4),(240,320),self.config,0)
        self.assertIsNone(T);self.assertFalse(r['ok'])


class Bank(unittest.TestCase):
    def test_ids_query_order_and_visibility_history(self):
        b=TrackBank(camera_matrix([100,100,10,10]),FastConfig(window=3));image=np.zeros((30,30),np.uint8)
        with patch('fast_front.track_pair',side_effect=lambda a,c,xy,*_: (xy+1,np.ones(len(xy),bool))):
            b.advance(0,image,np.eye(3));b.birth(0,np.array([[5,5],[7,7]]),[True,False])
            b.advance(1,image,np.eye(3));b.birth(1,np.array([[10,10],[12,12]]),[True,True])
            xy,vis=b.tracks(0,3,[1,0],[0,0]);np.testing.assert_array_equal(vis[:,0],[False,True,False]);np.testing.assert_array_equal(vis[:,1],[True,True,False])
            np.testing.assert_array_equal(xy[1,1],[6,6]);self.assertFalse(b.sources[0]['history'][1][1][1])
            b.advance(2,image,np.eye(3));b.birth(2,np.array([[8,8],[9,9]]),[True,True]);b.advance(3,image,np.eye(3))
            self.assertNotIn(0,b.sources)

    def test_neural_refresh_retrospective_but_not_unobserved_future(self):
        b=TrackBank(camera_matrix([100,100,10,10]),FastConfig());image=np.zeros((30,30),np.uint8)
        b.advance(0,image,np.eye(3));b.birth(0,[[5,5]],[False]);b.advance(1,image,np.eye(3));b.birth(1,[[10,10]],[True])
        b.seed(0,np.array([[1,10,10]]),np.array([[[9,10]],[[10,10]],[[11,10]]]),np.ones((3,1)),1)
        xy,vis=b.tracks(0,3,[1],[0]);np.testing.assert_array_equal(vis[:,0],[True,True,False]);np.testing.assert_array_equal(xy[0,0],[9,10])
        with self.assertRaises(ValueError):b.seed(0,np.array([[1,11,10]]),np.zeros((2,1,2)),np.ones((2,1)),1)

    def test_schedule_same_frame_fallback_and_period_bound(self):
        s=RefreshSchedule(FastConfig());seen=[]
        for i in range(25):
            s.begin(i)
            if i==9:s.force=True
            if i%2==0 and s.need_heavy():s.mark_heavy();seen.append(i)
            if s.manual_refresh():s.mark_heavy();seen.append(i)
        self.assertEqual(seen[:5],[0,2,4,6,9]);self.assertTrue(all(b-a<=6 for a,b in zip(seen,seen[1:])))


def pinned_fixture():
    """Real source methods; tiny CPU tensors and explicit synthetic NN/BA stubs."""
    import torch
    from einops import rearrange,repeat
    source=ROOT/'results/leapvo-runtime-20261108/vendor/leapvo.py';tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LEAPVO')
    names={'__call__','append_factors','remove_factors','__edges','get_queries','get_window_trajs','predict_target','keyframe'}
    node=ast.ClassDef(name='LEAPVO',bases=[],keywords=[],body=[m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name in names],decorator_list=[])
    class CPUDevices(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg=='device' and isinstance(node.value,ast.Constant) and node.value.value=='cuda':
                node.value=ast.Constant(value='cpu')
            return self.generic_visit(node)
    node=CPUDevices().visit(node)  # Only allocation device changes in this fixture.
    def mesh(a,b,**kw):
        x,y=torch.meshgrid(a,b,indexing='ij');return x.ravel(),y.ravel()
    ns=dict(torch=torch,rearrange=rearrange,repeat=repeat,flatmeshgrid=mesh);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),ns)
    class Config(dict):
        __getattr__=dict.__getitem__
    slam=ns['LEAPVO']();slam.N=96;slam.M=16;slam.P=1;slam.S=slam.S_slam=12;slam.kf_stride=2
    slam.cfg=types.SimpleNamespace(slam=Config(num_init=8,S_slam=12,MIN_TRACK_LEN=3,REMOVAL_WINDOW=20,VIS_THRESHOLD=.9))
    slam.n=slam.m=slam.counter=0;slam.is_initialized=False;slam.viewer=None
    slam.visualizer=types.SimpleNamespace(add_frame=lambda *a:None,add_track=lambda *a:None)
    slam.ht,slam.wd=128,160;slam.local_window=[];slam.tlist=[]
    slam.poses_=torch.zeros(96,7);slam.poses_[:,6]=1;slam.patches_=torch.zeros(96,16,3,1,1)
    slam.patches_valid_=torch.zeros(96,16,dtype=torch.bool);slam.frontend_query_valid=torch.ones(96,16,dtype=torch.bool)
    slam.dprior_w_=torch.ones(96*16);slam.colors_=torch.zeros(96,16,3,dtype=torch.uint8)
    slam.index_=torch.zeros(96,16,dtype=torch.long);slam.index_map_=torch.zeros(96,dtype=torch.long);slam.tstamps_=torch.zeros(96,dtype=torch.long)
    slam.ix=slam.index_.reshape(-1);slam.ii=slam.jj=slam.kk=torch.zeros(0,dtype=torch.long)
    slam.targets=slam.weights=torch.zeros(1,0,2);slam.frontend_stats=dict(tracker_calls=0);slam.heavy_frames=[];slam.raw_ba_calls=0
    x,y=np.meshgrid(np.linspace(40,120,4),np.linspace(30,98,4));points=np.c_[x.ravel(),y.ravel()].astype(np.float32)
    def preprocess(image,intrinsics):
        if len(slam.local_window)==12:slam.local_window.pop(0)
        slam.local_window.append(image)
    def generate(image):
        patches=torch.zeros(1,16,3,1,1);patches[0,:,:2,0,0]=torch.from_numpy(points);return patches,torch.zeros(1,16,3)
    def initialize():
        slam.patches_[slam.n,:,2]=.2
        if slam.n:slam.poses_[slam.n]=slam.poses_[slam.n-1]
    def tracks(video,queries):
        length=video.shape[1];tr=queries[:,:,1:][:,None].repeat(1,length,1,1).clone()
        tr[:,:,:,0]+=.2*(torch.arange(length)[None,:,None]-queries[:,:,0][:,None,:])
        slam.frontend_stats['tracker_calls']+=1;slam.heavy_frames.append(slam.n-1)
        return tr,torch.ones(tr.shape[:-1]),{}
    def update():
        slam.raw_ba_calls+=1
        # Known synthetic planar translation; not a real scene/backend test.
        slam.poses_[:slam.n,0]=torch.arange(slam.n)*(.2/120*5)
    slam.preprocess=preprocess;slam.generate_patches=generate;slam.init_motion=initialize;slam._compute_sparse_tracks=tracks;slam.update=update
    return slam,torch


class HookLifecycle(unittest.TestCase):
    def run_fixture(self,mode,fail_frame=None):
        import fast_front_hooks
        from fast_front_hooks import FastFrontend
        slam,torch=pinned_fixture();torch.set_num_threads(1);cv2.setNumThreads(1)
        rng=np.random.default_rng(9);texture=cv2.GaussianBlur(rng.integers(0,256,(128,160),dtype=np.uint8),(3,3),0)
        body=np.eye(4);body[:3,3]=[.1,.02,-.2];body[:3,:3]=Rotation.from_euler('z',.1).as_matrix()
        with tempfile.TemporaryDirectory() as tmp:
            t=1_600_000_000+np.arange(0,5,.01)
            gyro=GyroIntervals(t,np.zeros((len(t),3)),body[:3,:3],bias_seconds=0) if mode=='gyro' else None
            front=FastFrontend(slam,torch,mode,[120,120,80,64],body,tmp,gyro_stream=gyro)
            original=fast_front_hooks.metric_pose
            def pnp(*args):
                if args[-1]==fail_frame:return None,dict(ok=False,reason='injected_test_failure')
                return original(*args)
            try:
                with patch('fast_front_hooks.metric_pose',side_effect=pnp):
                    for frame in range(40):
                        image=cv2.warpAffine(texture,np.array([[1.,0,.2*frame],[0,1.,0]]),(160,128))
                        timestamp=1_600_000_000+frame*.1;front.begin_frame(frame,timestamp,image)
                        slam(timestamp,torch.from_numpy(np.repeat(image[None],3,0)),None);front.finish_frame()
                        self.assertEqual(slam.targets.shape[1],len(slam.kk));self.assertEqual(slam.weights.shape,slam.targets.shape)
            finally:stats=front.close()
            online=np.loadtxt(Path(tmp)/'online_traj_tum.txt')
        self.assertEqual(len(online),40);self.assertLess(np.max(np.abs(online[:,0]-(1_600_000_000+np.arange(40)*.1))),1e-6)
        np.testing.assert_allclose(pose_matrix(online[-1,1:]),np.linalg.inv(pose_matrix(slam.poses_[39].numpy()))@body,atol=1e-6)
        return slam,stats

    def test_real_pinned_call_edge_target_lifecycle_preserved(self):
        base,b=self.run_fixture('off');fast,f=self.run_fixture('visual')
        self.assertEqual(base.n,fast.n);self.assertEqual(f['counts']['frames'],40)
        self.assertLess(f['counts']['heavy_calls'],b['counts']['heavy_calls']*.8)
        self.assertLess(f['counts']['BA_calls'],b['counts']['BA_calls']*.8)
        self.assertGreater(f['counts']['pnp_ok'],20)

    def test_failure_on_nonstandard_parity_refreshes_current_frame(self):
        fast,stats=self.run_fixture('visual',fail_frame=9)
        self.assertIn(9,fast.heavy_frames);self.assertGreater(stats['counts']['manual_fallback_calls'],0)

    def test_zero_gyro_uses_same_visual_path_with_correct_camera_frame(self):
        visual,a=self.run_fixture('visual');gyro,b=self.run_fixture('gyro')
        np.testing.assert_allclose(visual.poses_[:40].numpy(),gyro.poses_[:40].numpy(),atol=1e-5)
        self.assertEqual(visual.heavy_frames,gyro.heavy_frames)
        self.assertEqual(b['counts']['gyro_seed_frames'],39)

    def test_off_mode_does_not_patch_existing_methods(self):
        from fast_front_hooks import FastFrontend
        slam,torch=pinned_fixture();methods=(slam.init_motion,slam.update,slam._compute_sparse_tracks)
        with tempfile.TemporaryDirectory() as tmp:
            front=FastFrontend(slam,torch,'off',[120,120,80,64],np.eye(4),tmp);front.close()
        self.assertEqual(methods,(slam.init_motion,slam.update,slam._compute_sparse_tracks))


if __name__=='__main__':unittest.main(verbosity=2)
