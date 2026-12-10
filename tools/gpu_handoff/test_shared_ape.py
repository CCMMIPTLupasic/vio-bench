import unittest
import numpy as np
from shared_ape import compare


class APETests(unittest.TestCase):
    def test_dense_gt_cannot_multiply_two_estimate_samples_into_support(self):
        gt=np.array([[0.,0,0,0],[.01,1,0,0],[.02,0,1,0],[.03,0,0,1]])
        with self.assertRaisesRegex(ValueError,'common'):
            compare(gt,{'two':gt[[0,3]]},.02,0.)

    def test_common_support_and_se3_do_not_fit_away_scale(self):
        xyz=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
        gt=np.column_stack([np.arange(5)*.1,xyz])
        shifted=gt.copy();shifted[:,1:]+=np.array([10,20,30])
        scaled=gt[:4].copy();scaled[:,1:]*=2
        result=compare(gt,{'shifted':shifted,'scaled':scaled},.02,0.)
        self.assertEqual(result['common_samples'],4)
        self.assertEqual(result['variants']['shifted']['matched_before_common'],5)
        self.assertLess(result['variants']['shifted']['ape_rmse_m'],1e-10)
        self.assertAlmostEqual(result['variants']['scaled']['ape_rmse_m'],.75)
        self.assertEqual(result['alignment_scale'],1.)

    def test_too_little_shared_support_and_bad_time_fail(self):
        a=np.array([[0.,0,0,0],[1.,1,0,0],[2.,0,1,0]])
        with self.assertRaises(ValueError):compare(a,{'short':a[:2]},.02,0.)
        b=a.copy();b[1,0]=0
        with self.assertRaises(ValueError):compare(a,{'duplicate':b},.02,0.)

    def test_long_route_alignment_preserves_known_se3_without_fp_warnings(self):
        t=np.linspace(0,120,1191)
        xyz=np.column_stack([800*t/120,20*np.sin(t/10),10*np.cos(t/7)])
        rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        est=np.einsum('ij,nj->ni',rotation,xyz)+[10.,20.,30.]
        with np.errstate(all='raise'):
            result=compare(np.column_stack([t,xyz]),{'est':np.column_stack([t,est])},1e-8,0.)
        self.assertLess(result['variants']['est']['ape_rmse_m'],1e-9)


if __name__=='__main__':unittest.main()
