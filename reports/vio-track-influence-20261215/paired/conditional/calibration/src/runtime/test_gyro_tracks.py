"""CPU known-motion and real frontend/BA contracts; no model/GPU execution."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from gyro_tracks import CameraGyro,GeometryConfig,GyroTrackFilter,read_config,translation_weights
from frontends import install_tracker,MeasurementCache,dataset_identity
import test_soft_scale_torch as ba_tests
from test_rgbd_inputs import fixture,pack

ROOT=Path(__file__).resolve().parents[2]
K=np.array([320.,325.,320.,240.])
SHAPE=(480,640)


def scene(seed=4,n=80,R=None,translation=None):
    rng=np.random.default_rng(seed)
    p=rng.uniform([80.,65.],[550.,410.],(n,2));z=rng.uniform(1.5,8.,n)
    R=Rotation.from_rotvec([.015,-.03,.02]).as_matrix() if R is None else R
    translation=np.array([.15,-.03,-.15]) if translation is None else np.asarray(translation)
    X=np.c_[(p[:,0]-K[2])/K[0],(p[:,1]-K[3])/K[1],np.ones(n)]*z[:,None]
    Y=X@R.T+translation
    q=Y[:,:2]/Y[:,2:]*K[:2]+K[2:]
    rho=1/z;precision=1/((.03+.02*z)/z**2)**2
    return p,q,rho,precision,R,translation


class GeometryTests(unittest.TestCase):
    def setUp(self):self.config=GeometryConfig(rotation_sigma_rad=.0001)

    def run_fit(self,p,q,rho,precision,R,valid=None):
        return translation_weights(p,q,rho,precision,np.ones(len(p),bool) if valid is None else valid,
                                   R,K,K,SHAPE,self.config)

    def test_known_metric_translation_with_outliers(self):
        p,q,rho,w,R,t=scene();q[:16]=np.random.default_rng(9).uniform([30,30],[600,440],(16,2))
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertTrue(report['ok'],report)
        np.testing.assert_allclose(report['translation_ji_m'],t,atol=1e-7)
        self.assertLess(np.median(weights[:16]),.2)
        np.testing.assert_array_equal(weights[16:],1.)

    def test_large_true_translation_parallax_survives_identity_gyro(self):
        p,q,rho,w,R,t=scene(R=np.eye(3),translation=[.5,0,0])
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertTrue(report['ok'],report)
        self.assertGreater(np.median(np.linalg.norm(q-p,axis=1)),20.)
        np.testing.assert_array_equal(weights,1.)
        np.testing.assert_allclose(report['translation_ji_m'],t,atol=1e-7)

    def test_noise_and_nonuniform_depth_precision(self):
        p,q,rho,w,R,t=scene();q+=np.random.default_rng(5).normal(0,.3,q.shape);w[::3]*=.1
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertTrue(report['ok'],report)
        np.testing.assert_allclose(report['translation_ji_m'],t,atol=.015)
        self.assertGreaterEqual(weights.min(),self.config.min_weight)
        self.assertLessEqual(report['final_clipped_cost'],report['initial_clipped_cost']+1e-10)

    def test_holes_and_insufficient_support_are_neutral_not_imputed(self):
        p,q,rho,w,R,t=scene();rho[:10]=0
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertTrue(report['ok'],report);np.testing.assert_array_equal(weights[:10],1.)
        w[:]=0;w[:5]=1
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertFalse(report['ok']);self.assertEqual(report['reason'],'too_few_metric_tracks')
        np.testing.assert_array_equal(weights,1.)

    def test_wrong_rotation_or_degenerate_tracks_fall_back(self):
        p,q,rho,w,R,t=scene()
        weights,report=self.run_fit(p,q,rho,w,Rotation.from_rotvec([.7,0,0]).as_matrix())
        self.assertFalse(report['ok'],report);np.testing.assert_array_equal(weights,1.)
        p[:]=[320,240];q[:]=[320,240]
        weights,report=self.run_fit(p,q,rho,w,np.eye(3))
        self.assertFalse(report['ok']);np.testing.assert_array_equal(weights,1.)

    def test_camera_intrinsics_change_and_spatial_support(self):
        p,q,rho,w,R,t=scene();K2=K*np.array([1.1,.9,1.,1.])
        q=(q-K[2:])/K[:2]*K2[:2]+K2[2:]
        weights,report=translation_weights(p,q,rho,w,np.ones(len(p),bool),R,K,K2,SHAPE,self.config)
        self.assertTrue(report['ok'],report);np.testing.assert_allclose(report['translation_ji_m'],t,atol=1e-7)
        p[:]=np.random.default_rng(8).uniform([250,180],[275,205],p.shape)
        z=1/rho;X=np.c_[(p[:,0]-320)/320,(p[:,1]-240)/325,np.ones(len(p))]*z[:,None]
        Y=X@R.T+t;q=Y[:,:2]/Y[:,2:]*K[:2]+K[2:]
        weights,report=self.run_fit(p,q,rho,w,R)
        self.assertFalse(report['ok']);np.testing.assert_array_equal(weights,1.)


class GyroTests(unittest.TestCase):
    def stream(self,times=None,rates=None,T=None,**kwargs):
        times=np.arange(101)*.01 if times is None else np.asarray(times)
        rates=np.tile([0,0,.2],(len(times),1)) if rates is None else rates
        return CameraGyro(times,rates,np.eye(4) if T is None else T,
            bias_rad_s=kwargs.get('bias',[0,0,0]),time_offset_s=kwargs.get('offset',0.),max_gap_s=.02)

    def test_camera_transform_direction_bias_and_reverse_interval(self):
        T=np.eye(4);T[:3,:3]=Rotation.from_rotvec([.6,.1,-.2]).as_matrix()
        bias=np.array([.01,-.02,.03]);w=np.tile([0,0,.2],(101,1))+bias
        gyro=self.stream(rates=w,T=T,bias=bias)
        expected=T[:3,:3].T@Rotation.from_rotvec([0,0,-.12]).as_matrix()@T[:3,:3]
        np.testing.assert_allclose(gyro.relative(.1,.7),expected,atol=1e-12)
        np.testing.assert_allclose(gyro.relative(.7,.1),expected.T,atol=1e-12)

    def test_noncommuting_increments_are_composed_in_time_order(self):
        times=[0.,.01,.02,.03];rates=np.array([[1.,0,0],[0,2.,0],[0,0,3.],[0,0,0]])
        g=self.stream(times,rates)
        independent=(Rotation.from_rotvec([.01,0,0])*Rotation.from_rotvec([0,.02,0])*
                     Rotation.from_rotvec([0,0,.03])).inv().as_matrix()
        np.testing.assert_allclose(g.relative(0.,.03),independent,atol=1e-12)

    def test_missing_start_gap_offset_and_no_future_samples(self):
        g=self.stream(times=np.arange(101)*.01+.016)
        self.assertIsNone(g.relative(0.,.1));self.assertIsNotNone(g.relative(.1,.2))
        times=np.r_[np.arange(40)*.01,np.arange(50,101)*.01]
        self.assertIsNone(self.stream(times).relative(.35,.55))
        a=self.stream(offset=.02);self.assertIsNone(a.relative(0.,.1))
        w=np.tile([0,0,.2],(101,1));w[51:]=1000
        np.testing.assert_allclose(self.stream(rates=w).relative(.1,.5),self.stream().relative(.1,.5))


class RuntimeTests(unittest.TestCase):
    def filter(self,n=80):
        times=np.arange(4)*.1
        gyro=CameraGyro(np.arange(31)*.01,np.zeros((31,3)),np.eye(4),
                        bias_rad_s=[0,0,0],time_offset_s=0,max_gap_s=.02)
        p,q,rho,precision,_,t=scene(n=n,R=np.eye(3))
        # Test provider models exact source pixel observations, not BA depths.
        def sample(frames,xy):return rho.copy(),precision.copy(),np.ones(n,bool)
        return GyroTrackFilter(gyro,times,K,SHAPE,sample,n,config=GeometryConfig()),p,q

    def test_raw_coordinates_and_visibility_unchanged_and_lookup_is_not_cumulative(self):
        obj,p,q=self.filter();q[:16]=[50,430]
        queries=np.c_[np.zeros(len(p)),p][None];tracks=np.stack([p,q,q,q])[None]
        visibility=np.ones(tracks.shape[:-1]);before=[x.copy() for x in (queries,tracks,visibility)]
        obj.update(queries,tracks,visibility,start=0,prediction=4,query_valid=np.ones(len(p),bool))
        for x,y in zip((queries,tracks,visibility),before):np.testing.assert_array_equal(x,y)
        points=torch.arange(len(p));target=torch.ones(len(p),dtype=torch.long)
        a=obj.weights(points,target);b=obj.weights(points,target)
        torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertLess(float(a[:16].median()),.3)
        torch.testing.assert_close(obj.weights(points,torch.zeros_like(target)),torch.ones(len(p)))
        torch.testing.assert_close(obj.weights(points+1000,target),torch.ones(len(p)))

    def test_actual_cached_frontend_preserves_raw_output_and_valid_query_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'intrinsics.yaml').write_text('camera: fixture')
            (root/'mav0/cam0').mkdir(parents=True);(root/'mav0/cam0/data.csv').write_text('0,0.png')
            args=SimpleNamespace(asl=str(root),stride=1,patches=80,max_frames=None,t_max=None,
                seed=0,initial_depth_seed=0,tracker='cached')
            LV=SimpleNamespace(LEAPVO=type('SLAM',(),{}));install_tracker(LV,args,torch)
            obj,p,q=self.filter();queries=torch.tensor(np.c_[np.zeros(len(p)),p][None])
            tracks=torch.tensor(np.stack([p,q,q,q])[None],dtype=torch.float32);vis=torch.ones(1,4,len(p))
            slam=LV.LEAPVO();slam.n=4;slam.M=len(p);slam.local_window=list(range(4));slam.frontend_stats={'cache_reads':0}
            slam.frontend_query_valid=torch.ones((4,len(p)),dtype=torch.bool);slam.gyro_track_filter=obj
            cache=dict(queries=queries.numpy(),tracks=tracks.numpy(),visibility=vis.numpy())
            slam.frontend_track_input=SimpleNamespace(load=lambda fid:cache)
            xy,v,extra=slam._compute_sparse_tracks(torch.zeros(1,4,3,*SHAPE),queries)
            torch.testing.assert_close(xy,tracks,rtol=0,atol=0);torch.testing.assert_close(v,vis)
            self.assertEqual(obj.summary['predictions'],1);self.assertEqual(extra,{})

    def test_each_query_uses_its_own_birth_depth_and_point_identity(self):
        p,q,rho,precision,_,t=scene(R=np.eye(3));n=len(p)
        X=np.c_[(p[:,0]-K[2])/K[0],(p[:,1]-K[3])/K[1],np.ones(n)]/rho[:,None]
        def pixels(k):
            Y=X+k*t;return Y[:,:2]/Y[:,2:]*K[:2]+K[2:]
        def sample(frames,xy):
            depth=X[np.arange(len(frames))%n,2]+frames*t[2]
            return 1/depth,1/((.03+.02*depth)/depth**2)**2,np.ones(len(frames),bool)
        gyro=CameraGyro(np.arange(31)*.01,np.zeros((31,3)),np.eye(4),
                        bias_rad_s=[0,0,0],time_offset_s=0,max_gap_s=.02)
        obj=GyroTrackFilter(gyro,np.arange(4)*.1,K,SHAPE,sample,n,config=GeometryConfig())
        queries=np.r_[np.c_[np.zeros(n),pixels(0)],np.c_[np.ones(n),pixels(1)]]
        tracks=np.stack([np.tile(pixels(k),(2,1)) for k in range(4)])
        tracks[2,n:n+16]=[50,430]
        obj.update(queries,tracks,np.ones((4,2*n)),start=0,prediction=4,query_valid=np.ones(2*n,bool))
        weights=obj.weights(torch.arange(2*n),torch.full((2*n,),2))
        torch.testing.assert_close(weights[:n],torch.ones(n))
        self.assertLess(float(weights[n:n+16].median()),.3)
        np.testing.assert_array_equal(queries[:n,0],0);np.testing.assert_array_equal(queries[n:,0],1)

    def test_actual_BA_matches_independently_scaled_visual_weights(self):
        base=ba_tests.ActualBATensorTests();base.setUp();scale=torch.tensor([.1,.2,.3,1.,1.,.4,.9,.8],dtype=torch.float64)
        factory=ba_tests.ba_factory(ROOT/'methods/leapvo/leap_stereo.py')
        slam=copy.deepcopy(base.slam);slam.gyro_track_filter=SimpleNamespace(weights=lambda kk,jj:scale)
        actual=factory(base.mod,slam)(*base.args)
        args=list(base.args);args[4]=args[4]*scale[None,:,None]
        expected=factory(base.mod,copy.deepcopy(base.slam))(*args)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

    def test_actual_BA_scales_target_depth_factor_but_keeps_source_birth_prior(self):
        base=ba_tests.ActualBATensorTests();base.setUp();scale=torch.full((8,),.25,dtype=torch.float64)
        factory=ba_tests.ba_factory(ROOT/'methods/leapvo/leap_stereo.py')
        def depth_rows(*args,**kwargs):
            n=8;dtype=torch.float64
            return (torch.ones(1,n,1,1,dtype=dtype)*.01,torch.ones(1,n,1,6,dtype=dtype)*.1,
                torch.ones(1,n,1,6,dtype=dtype)*.2,torch.ones(1,n,1,1,dtype=dtype)*.3,
                torch.ones(1,n,1,1,dtype=dtype)*10)
        slam=copy.deepcopy(base.slam);slam.gyro_track_filter=SimpleNamespace(weights=lambda kk,jj:scale)
        slam.tracked_depth=SimpleNamespace(rows=depth_rows)
        actual=factory(base.mod,slam)(*base.args)
        expected_slam=copy.deepcopy(base.slam)
        def scaled_depth(*a,**kw):
            r,Ji,Jj,Jz,w=depth_rows(*a,**kw);return r,Ji,Jj,Jz,w*.25
        expected_slam.tracked_depth=SimpleNamespace(rows=scaled_depth)
        args=list(base.args);args[4]=args[4]*.25
        expected=factory(base.mod,expected_slam)(*args)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(slam.dprior_w_,base.slam.dprior_w_)

    def test_cli_preflight_accepts_partial_imu_without_touching_cache_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root,depth,stamps=fixture(temp);pack(root,depth);original=dataset_identity(root)
            folder=root/'mav0/imu0';folder.mkdir(parents=True)
            # Starts after first image; the second image interval has real data.
            (folder/'data.csv').write_text('\n'.join(f'{stamps[0]+i*1_000_000},0,0,.1,0,0,9.8' for i in range(10,91)))
            cfg=dict(schema='vio-bench.gyro-track.v1',gyro_units='rad/s',timestamp_units='ns',T_imu_cam=np.eye(4).tolist(),
                     gyro_bias_rad_s=[0,0,0],time_offset_s=0.,max_gap_s=.02,geometry={})
            path=root/'track-gyro.json';path.write_text(json.dumps(cfg))
            cmd=[sys.executable,str(ROOT/'methods/leapvo/leap_stereo.py'),'--asl',str(root),'--mode','rgbd',
                 '--stride','1','--z-max','20','--preflight-only','--rgbd-depth-observations','tracked',
                 '--tracker','cached','--track-filter','common','--track-gyro-config',str(path)]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);report=json.loads(result.stdout)
            self.assertTrue(report['imu_used']);self.assertEqual(report['track_gyro']['coverage']['unavailable'],1)
            self.assertEqual(dataset_identity(root),original)
            bad=subprocess.run(cmd+['--mode','rgbd_gyro'],capture_output=True,text=True)
            self.assertNotEqual(bad.returncode,0)

    def test_no_cuda_context_or_models(self):self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
