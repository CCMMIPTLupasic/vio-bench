"""CPU checks for real depth formats, invalid measurements and edge contamination."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registered_depth import decode_depth, inverse_depth_prior


class RegisteredDepthTest(unittest.TestCase):
    def test_millimetres_padding_and_big_endian(self):
        data=np.array([[1000,2000,999],[0,3000,999]],dtype='>u2')
        message=SimpleNamespace(encoding='16UC1',is_bigendian=True,height=2,width=2,step=6,data=data.tobytes())
        result=decode_depth(message)
        np.testing.assert_allclose(result, [[1,2],[np.nan,3]], equal_nan=True)

    def test_float_metres_invalid_and_no_fill(self):
        data=np.array([[1,np.inf],[np.nan,-1]],dtype='<f4')
        message=SimpleNamespace(encoding='32FC1',is_bigendian=False,height=2,width=2,step=8,data=data.tobytes())
        result=decode_depth(message)
        self.assertEqual(result[0,0],1)
        self.assertEqual(np.isnan(result).sum(),3)

    def test_surface_boundary_cannot_anchor_far_tree_to_near_leaf(self):
        z=np.full((9,12),2.,np.float32);z[:,6:]=10;z[4,3]=np.nan
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=20,sigma_abs_m=.03,sigma_rel=.02)
        self.assertGreater(w[4,1],0)
        self.assertEqual(w[4,3],0)
        self.assertEqual(rho[4,3],0)
        self.assertTrue(np.all(w[:,5:7]==0))
        self.assertAlmostEqual(float(rho[4,9]),.1,places=6)
        self.assertAlmostEqual(float(w[4,1]),1/((.03+.02*2)/4)**2,places=3)

    def test_empty_depth_windows_have_no_priors_or_numeric_overflow(self):
        z=np.full((9,12),np.nan,np.float32)
        with np.errstate(all='raise'):
            rho,w=inverse_depth_prior(z,z_min=.3,z_max=12,sigma_abs_m=.03,sigma_rel=.02)
        self.assertFalse(rho.any())
        self.assertFalse(w.any())


if __name__=='__main__':unittest.main()
