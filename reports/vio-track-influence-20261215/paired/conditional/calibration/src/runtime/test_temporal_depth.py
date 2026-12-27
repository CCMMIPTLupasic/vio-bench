"""Independent geometry/normal-equation checks; CPU tensors, no model inference."""
import copy
import tempfile
from pathlib import Path
import types
import unittest

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
import torch

from temporal_depth import TrackedDepth,geometry,sample_maps
from test_soft_scale_torch import ba_factory,helpers

ROOT=Path(__file__).resolve().parents[2]


def matrix(rot,translation):
    T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(rot).as_matrix();T[:3,3]=translation
    return T


def retract(T,dx):
    v,w=dx[:3],dx[3:];A=np.zeros((4,4));A[:3,3]=v
    A[:3,:3]=[[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]]
    return expm(A)@T


class SamplingTests(unittest.TestCase):
    def test_holes_boundaries_nonfinite_are_not_filled_or_clamped(self):
        rho=np.full((5,7),.5);w=np.full((5,7),100.);rho[2,2]=0;w[3,3]=0
        with np.errstate(all='raise'):
            m,p,v=sample_maps(rho,w,[[1,1],[2,2],[3,3],[-.1,1],[7,1],[6.9,1],[np.nan,1],[1e100,1]])
        np.testing.assert_array_equal(v,[1,0,0,0,0,0,0,0])
        np.testing.assert_array_equal(m,[.5,0,0,0,0,0,0,0]);np.testing.assert_array_equal(p,[100,0,0,0,0,0,0,0])

    def test_cache_is_bounded_and_reuses_loaded_maps(self):
        calls=[]
        def load(i):calls.append(i);return np.ones((3,4)),np.ones((3,4))
        obj=TrackedDepth(load,cache_frames=2)
        for i in [0,1,1,2,3]:obj.sample(np.array([i]),np.array([[1,1]]))
        self.assertEqual(calls,[0,1,2,3]);self.assertEqual(len(obj.cache),2)
        self.assertEqual(obj.summary['peak_cached_maps'],2)
        self.assertEqual(obj.summary['peak_cached_bytes'],2*3*4*8*2)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.T=np.array([matrix([.1,-.2,.05],[.3,-.1,.2]),matrix([-.04,.08,-.12],[-.2,.4,.1])])
        self.patch=np.array([[[[40.]],[[29.]],[[.4]]]])
        self.K=np.array([[90.,95.,31.,24.],[90.,95.,31.,24.]])
        self.ii=torch.tensor([0]);self.jj=torch.tensor([1]);self.kk=torch.tensor([0])

    def result(self,T=None,patch=None):
        return geometry(torch.tensor((self.T if T is None else T)[None]),
            torch.tensor((self.patch if patch is None else patch)[None]),torch.tensor(self.K[None]),self.ii,self.jj,self.kk)

    def independent(self,T,patch):
        u,v,rho=patch[0,:,0,0];fx,fy,cx,cy=self.K[0]
        Xi=np.array([(u-cx)/fx,(v-cy)/fy,1.])/rho
        Xj=T[1]@np.linalg.inv(T[0])@np.r_[Xi,1.]
        return 1/Xj[2]

    def test_target_frame_depth_and_both_pose_jacobians_against_expm(self):
        pred,Ji,Jj,Jz,valid=self.result();self.assertTrue(bool(valid[0]))
        self.assertAlmostEqual(float(pred[0]),self.independent(self.T,self.patch),places=12)
        eps=1e-6
        for camera,J in [(0,Ji),(1,Jj)]:
            for k in range(6):
                dx=np.zeros(6);dx[k]=eps;plus=self.T.copy();minus=self.T.copy()
                plus[camera]=retract(plus[camera],dx);minus[camera]=retract(minus[camera],-dx)
                numeric=(self.independent(plus,self.patch)-self.independent(minus,self.patch))/(2*eps)
                self.assertAlmostEqual(float(J[0,k]),numeric,places=8)
        plus=self.patch.copy();minus=self.patch.copy();plus[0,2]+=eps;minus[0,2]-=eps
        numeric=(self.independent(self.T,plus)-self.independent(self.T,minus))/(2*eps)
        self.assertAlmostEqual(float(Jz[0,0]),numeric,places=8)

    def test_forward_translation_changes_target_depth(self):
        T=np.repeat(np.eye(4)[None],2,axis=0);T[1,2,3]=-.5
        patch=self.patch.copy();patch[0,2]=.5
        pred,*_=self.result(T,patch)
        self.assertAlmostEqual(float(pred[0]),1/1.5,places=12)
        self.assertNotAlmostEqual(float(pred[0]),.5)

    def test_behind_camera_is_zeroed(self):
        T=np.repeat(np.eye(4)[None],2,axis=0);T[1,2,3]=-10
        pred,Ji,Jj,Jz,valid=self.result(T)
        self.assertFalse(bool(valid[0]))
        for x in [pred,Ji,Jj,Jz]:self.assertTrue(torch.equal(x,torch.zeros_like(x)))


class FactorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.dtype=torch.float64
        self.poses=torch.eye(4,dtype=self.dtype).repeat(1,3,1,1)
        self.poses[0,1,2,3]=-.5;self.poses[0,2,2,3]=-1.
        self.patch=torch.tensor([[[[2.]],[[2.]],[[.5]]]],dtype=self.dtype).unsqueeze(0)
        self.intrinsics=torch.tensor([[[10.,10.,2.,2.]]*3],dtype=self.dtype)

    def rows(self,obj,ii,jj,kk=None,weights=None,birth=None):
        n=len(ii);ii=torch.tensor(ii);jj=torch.tensor(jj);kk=torch.tensor([0]*n if kk is None else kk)
        targets=torch.tensor([[[2.,2.]]*n],dtype=self.dtype)
        weights=torch.ones((1,n,2,1),dtype=self.dtype) if weights is None else weights
        return obj.rows(self.poses,self.patch,self.intrinsics,targets,weights,ii,jj,kk,frame=2,birth_weights=birth)

    def test_depth_can_appear_after_birth_and_timestamp_and_units_are_saved(self):
        def load(f):return np.full((5,5),0 if f==0 else .4),np.full((5,5),100.)
        with tempfile.TemporaryDirectory() as out:
            obj=TrackedDepth(load,out=out,timestamps=[10.,10.1,10.2],dump_history=True)
            result=self.rows(obj,[0],[1],birth=torch.zeros(1))
            self.assertGreater(float(result[-1].sum()),0)
            self.assertEqual(obj.summary['accepted_without_birth_depth'],1)
            with np.load(Path(out)/'track_depth_latest.npz') as z:
                self.assertEqual(float(z['observed_z_m'][0]),2.5)
                self.assertAlmostEqual(float(z['predicted_z_m'][0]),1.5)
                self.assertAlmostEqual(float(z['target_time_s'][0]),10.1)
                self.assertFalse(z['birth_depth_available'][0]);self.assertTrue(z['factor_accepted'][0])
            self.assertTrue((Path(out)/'track_depth/frame_000002.npz').exists())

    def test_repeated_pair_and_birth_self_are_not_counted_twice(self):
        obj=TrackedDepth(lambda f:(np.full((5,5),.5),np.full((5,5),100.)))
        self.rows(obj,[0,0,0],[0,1,1])
        np.testing.assert_array_equal(obj.latest['factor_accepted'],[False,False,True])

    def test_invisible_and_behind_camera_have_no_depth_force(self):
        obj=TrackedDepth(lambda f:(np.full((5,5),.5),np.full((5,5),100.)))
        weights=torch.zeros((1,1,2,1),dtype=self.dtype)
        self.assertEqual(float(self.rows(obj,[0],[1],weights=weights)[-1].sum()),0.)
        self.poses[0,1,2,3]=-10
        self.assertEqual(float(self.rows(obj,[0],[1])[-1].sum()),0.)

    def test_robust_weight_downweights_large_error_without_inventing_missing_depth(self):
        obj=TrackedDepth(lambda f:(np.full((5,5),10.),np.full((5,5),100.)))
        W=self.rows(obj,[0],[1])[-1]
        self.assertGreater(float(W.sum()),0);self.assertLess(float(W.sum()),100.)
        missing=TrackedDepth(lambda f:(np.zeros((5,5)),np.zeros((5,5))))
        self.assertEqual(float(self.rows(missing,[0],[1])[-1].sum()),0.)

    def fixture(self,obj):
        # One source depth shared by two target poses; visual rows are zero to
        # isolate the actual added metric factors in the production BA hook.
        ii=torch.tensor([0,0]);jj=torch.tensor([1,2]);kk=torch.tensor([0,0])
        coords=torch.full((1,2,1,1,2),2.,dtype=self.dtype);valid=torch.ones(1,2,dtype=self.dtype)
        Ji=torch.zeros((1,2,2,6),dtype=self.dtype);Jj=Ji.clone();Jz=torch.zeros((1,2,2,1),dtype=self.dtype)
        mod=helpers(coords,valid,Ji,Jj,Jz)
        slam=types.SimpleNamespace(counter=2,tlist=[0.,.1,.2],dprior_=torch.zeros(1,dtype=self.dtype),
            dprior_w_=torch.zeros(1,dtype=self.dtype),depth_prior=True,gyro_prior=False,tracked_depth=obj)
        args=(self.poses,self.patch,self.intrinsics,coords[:,:,0,0],torch.ones((1,2,2),dtype=self.dtype),.01,ii,jj,kk,[0,0,5,5])
        return mod,slam,args

    def test_actual_BA_coupled_step_matches_independent_full_normal_system(self):
        obj=TrackedDepth(lambda f:(np.full((5,5),.5),np.full((5,5),100.)),huber_sigma=100.)
        mod,slam,args=self.fixture(obj)
        dx,patch=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(mod,slam)(*args,ep=.2)
        pred,Ji,Jj,Jz,_=geometry(self.poses,self.patch,self.intrinsics,args[6],args[7],args[8])
        J=np.zeros((2,13));J[0,:6]=Jj[0];J[1,6:12]=Jj[1];J[:,-1]=Jz[:,0]
        W=np.eye(2)*100;H=J.T@W@J;g=J.T@W@(.5-pred.numpy())
        # Source depth has lambda .01. Pose damping is applied to the Schur
        # complement, matching production; solve the equivalent full matrix.
        H[-1,-1]+=.01;S=H[:12,:12]-np.outer(H[:12,-1],H[-1,:12])/H[-1,-1]
        H[:12,:12]+=np.diag(.2+1e-4*np.diag(S))
        full=np.linalg.solve(H,g)
        np.testing.assert_allclose(dx.numpy().reshape(-1),full[:12],atol=1e-10)
        self.assertAlmostEqual(float(patch[0,0,2,0,0]-.5),full[-1],places=10)

    def test_structure_only_uses_later_depth_without_replacing_source_frame_value(self):
        obj=TrackedDepth(lambda f:(np.full((5,5),.4),np.full((5,5),100.)),huber_sigma=100.)
        mod,slam,args=self.fixture(obj)
        _,patch=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(mod,slam)(*args,structure_only=True)
        self.assertLess(float(patch[0,0,2,0,0]),.5)
        self.assertNotAlmostEqual(float(patch[0,0,2,0,0]),.4)

    def test_disabled_hook_keeps_exact_legacy_result(self):
        obj=TrackedDepth(lambda f:(np.zeros((5,5)),np.zeros((5,5))))
        mod,slam,args=self.fixture(obj);legacy=copy.copy(slam);del legacy.tracked_depth
        a=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(mod,slam)(*args)
        b=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(mod,legacy)(*args)
        for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))

    def test_no_CUDA_context(self):self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
