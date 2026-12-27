import unittest
import numpy as np
from depth_policy import stereo_matcher,left_right_gate,point_prior_gate


class StereoPolicyTests(unittest.TestCase):
    def test_known_stereo_translation_has_consistent_disparity_sign(self):
        import cv2
        rng=np.random.default_rng(7);left=rng.integers(0,256,(150,512),dtype=np.uint8)
        right=np.zeros_like(left);right[:,:-8]=left[:,8:]
        dl=stereo_matcher(cv2,64).compute(left,right).astype(float)/16
        dr=stereo_matcher(cv2,64,True).compute(right,left).astype(float)/16
        valid,error=left_right_gate(dl,dr,64)
        self.assertAlmostEqual(np.median(dl[20:-20,100:-100]),8,places=2)
        self.assertAlmostEqual(np.median(dr[20:-20,100:-100]),-8,places=2)
        self.assertGreater(valid[20:-20,100:-100].mean(),.95)
        corrupted=dr.copy();corrupted[:]-=4
        bad,_=left_right_gate(dl,corrupted,64)
        self.assertLess(bad[20:-20,100:-100].mean(),.05)

    def test_random_control_matches_actual_reliable_prior_count(self):
        candidates=np.array([True,True,False,True,True,False]);gate=np.array([True,False,True,True,False,True])
        real=point_prior_gate(candidates,gate,'lr1',4)
        random=point_prior_gate(candidates,gate,'random_lr1',4)
        self.assertEqual(real.sum(),random.sum());self.assertFalse(random[~candidates].any())
        np.testing.assert_array_equal(random,point_prior_gate(candidates,gate,'random_lr1',4))


if __name__=='__main__':unittest.main()
