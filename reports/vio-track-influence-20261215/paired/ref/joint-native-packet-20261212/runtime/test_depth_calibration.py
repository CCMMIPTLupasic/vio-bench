import unittest
import numpy as np
from depth_calibration import calibrated_depth_prior


class DepthCalibrationTests(unittest.TestCase):
    def test_scale_preserves_projection_and_conditional_prior_error(self):
        rho=np.array([.04,.1,.25]);prior=rho+np.array([.003,-.002,.001]);w=np.array([20.,30.,40.]);s=1.1857584833741417
        corrected,weight=calibrated_depth_prior(prior,w,s)
        np.testing.assert_allclose((rho/s-corrected)*np.sqrt(weight),(rho-prior)*np.sqrt(w),atol=1e-16)
        points=np.array([[1.,2.,4.],[-2.,1.,8.]])
        np.testing.assert_allclose(points[:,:2]/points[:,2:],(s*points)[:,:2]/(s*points)[:,2:])

    def test_unit_scale_is_identity_and_invalid_scale_is_rejected(self):
        rho=np.array([.1,.2]);w=np.array([10.,20.]);r,ww=calibrated_depth_prior(rho,w,1.)
        np.testing.assert_array_equal(r,rho);np.testing.assert_array_equal(ww,w)
        for s in (0.,float('nan'),float('inf'),3.):
            with self.assertRaises(ValueError):calibrated_depth_prior(rho,w,s)


if __name__=='__main__':unittest.main()
