import unittest
from types import SimpleNamespace
import numpy as np
import torch
from confidence_depth import ConfidenceBank, predict_with_confidence, validate_options, track_cache_identity, configure_slam


class Core:
    def __init__(self):self.calls=0
    def forward(self,video,queries):
        self.calls+=1
        confidence=torch.tensor([[[.2,.3,.8],[.4,.5,.8],[.6,.7,.8]]])
        if self.calls==2:confidence+=.1
        return torch.zeros(1,3,3,2),torch.ones(1,3,3),confidence,None


class Predictor:
    def __init__(self):self.model=Core()
    def __call__(self,*,video,queries,backward_tracking):
        result=self.model.forward(video,queries) # bypasses nn.Module forward hooks
        if backward_tracking:self.model.forward(video.flip(1),queries)
        return result[0][:,:,:2],result[1][:,:,:2]>0


class CaptureTests(unittest.TestCase):
    def test_support_queries_trimmed_without_promoting_raw_query_confidence(self):
        predictor=Predictor();queries=torch.tensor([[[0.,1.,1.],[2.,2.,2.]]]);video=torch.zeros(1,3,3,4,4)
        xy,visibility,confidence=predict_with_confidence(predictor,video,queries,False)
        self.assertEqual(confidence.shape,(1,3,2));self.assertTrue(visibility.all())
        torch.testing.assert_close(confidence,torch.tensor([[[.2,.3],[.4,.5],[.6,.7]]]))
        self.assertNotIn('forward',predictor.model.__dict__)

    def test_backward_time_mapping_and_no_changes_to_returned_coordinates_or_visibility(self):
        predictor=Predictor();queries=torch.tensor([[[0.,1.,1.],[2.,2.,2.]]]);video=torch.zeros(1,3,3,4,4)
        xy,visibility,confidence=predict_with_confidence(predictor,video,queries,True)
        torch.testing.assert_close(confidence,torch.tensor([[[.2,.8],[.4,.6],[.6,.7]]]))
        self.assertTrue((xy==0).all());self.assertTrue(visibility.all())

    def test_missing_head_and_exception_restore_original_forward(self):
        for bad in [True,False]:
            predictor=Predictor()
            def forward(*a,**kw):
                if bad:raise RuntimeError('model failed')
                return (None,None)
            predictor.model.forward=forward
            with self.assertRaises((ValueError,RuntimeError)):
                predict_with_confidence(predictor,torch.zeros(1,3,3,4,4),torch.zeros(1,2,3),False)
            self.assertIs(predictor.model.forward,forward)


class BankTests(unittest.TestCase):
    def test_soft_precision_scales_scores_without_fabricating_missing_values(self):
        bank=ConfidenceBank(0.,mode='soft',power=2.)
        np.testing.assert_allclose(bank.precision_multipliers(np.array([.2,.5,1.,np.nan])),[.04,.25,1.,1.])
        for power in [0.,-1.,float('nan')]:
            with self.assertRaises(ValueError):ConfidenceBank(0.,mode='soft',power=power)

    def test_soft_mode_requests_capture_and_gate_without_threshold(self):
        args=SimpleNamespace(tracker='cotracker3',track_filter='common',track_depth_confidence_min=None,
            record_track_confidence=False,track_depth_confidence_mode='soft',track_depth_confidence_power=1.,
            track_depth_confidence_scope='missing-birth',depth_source='registered',rgbd_depth_observations='tracked')
        validate_options(args);slam=SimpleNamespace(frontend_stats={},tracked_depth=SimpleNamespace())
        configure_slam(slam,args)
        self.assertIs(slam.tracked_depth.confidence_filter,slam.track_confidence)
        self.assertIn('track_confidence',track_cache_identity({},args))

    def test_explicit_policy_and_cache_contract(self):
        args=SimpleNamespace(tracker='cotracker3',track_filter='common',track_depth_confidence_min=None,
            record_track_confidence=False,track_depth_confidence_scope='missing-birth',
            depth_source='registered',rgbd_depth_observations='tracked')
        identity={'schema':1};self.assertEqual(track_cache_identity(identity,args),identity)
        slam=SimpleNamespace();configure_slam(slam,args);self.assertFalse(hasattr(slam,'track_confidence'))
        args.record_track_confidence=True;validate_options(args)
        self.assertIn('track_confidence',track_cache_identity(identity,args));self.assertEqual(identity,{'schema':1})
        slam.frontend_stats={};configure_slam(slam,args)
        self.assertFalse(slam.track_confidence.summary['applied_to_depth'])
        for value in [float('nan'),float('inf'),-.1,1.1]:
            args.track_depth_confidence_min=value
            with self.assertRaises(ValueError):validate_options(args)
        args.track_depth_confidence_min=.9;args.depth_source='stereo'
        with self.assertRaises(ValueError):validate_options(args)
        args.depth_source='registered';args.track_image_refine=True
        with self.assertRaises(ValueError):validate_options(args)

    def bank(self,score=.9,**kwargs):
        bank=ConfidenceBank(score,**kwargs)
        bank.record(np.array([10,11,12,13]),np.array([2,3]),np.ones((2,4,2)),
                    np.array([[.95,.2,np.nan,1.1],[.96,.3,.8,.99]]),prediction=3)
        return bank

    def test_gate_missing_birth_only_keep_original_birth_and_candidate_mask(self):
        bank=self.bank();candidate=np.array([True,True,True,False])
        out,confidence=bank.filter_rows(np.array([10,11,12,13]),np.array([2]*4),np.ones((4,2)),candidate,np.array([0.,1.,0.,0.]),frame=3)
        np.testing.assert_array_equal(out,[True,True,False,False]);np.testing.assert_array_equal(candidate,[True,True,True,False])
        self.assertTrue(np.isnan(confidence[2]));self.assertEqual(bank.summary['rejected_invalid'],1)

    def test_low_missing_mismatched_and_out_of_range_scores_fail_closed(self):
        bank=self.bank();xy=np.ones((5,2));xy[0,0]+=1
        out,_=bank.filter_rows(np.array([10,11,12,13,99]),np.array([2]*5),xy,np.ones(5,bool),np.zeros(5),frame=3)
        self.assertFalse(out.any())
        self.assertEqual(bank.summary['rejected_coordinate_mismatch'],1)
        self.assertEqual(bank.summary['rejected_low'],1)
        self.assertEqual(bank.summary['rejected_invalid'],2)
        self.assertEqual(bank.summary['rejected_missing'],1)

    def test_all_scope_and_missing_birth_metadata_validation(self):
        bank=self.bank(scope='all')
        out,_=bank.filter_rows(np.array([11]),np.array([2]),np.ones((1,2)),np.ones(1,bool),np.ones(1),frame=3)
        self.assertFalse(out[0])
        with self.assertRaises(ValueError):
            self.bank().filter_rows(np.array([10]),np.array([2]),np.ones((1,2)),np.ones(1,bool),None,frame=3)

    def test_prefix_and_memory_and_future_observation_rejection(self):
        bank=self.bank(retain_frames=2)
        out,_=bank.filter_rows(np.array([10]),np.array([2]),np.ones((1,2)),np.ones(1,bool),np.zeros(1),frame=3)
        self.assertTrue(out[0])
        with self.assertRaises(ValueError):bank.record([10],[9],np.ones((1,1,2)),np.ones((1,1)),prediction=8)
        bank.record([20],[5],np.ones((1,1,2)),np.ones((1,1)),prediction=5)
        self.assertNotIn(2,bank.frames);self.assertLessEqual(len(bank.frames),2)


if __name__=='__main__':unittest.main()
