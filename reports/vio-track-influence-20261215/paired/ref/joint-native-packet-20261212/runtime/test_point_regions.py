import unittest
import numpy as np
from audit_point_regions import texture_maps,describe


class PointRegionTests(unittest.TestCase):
    def test_uniform_image_has_no_corner_information(self):
        mean,std,eigen=texture_maps(np.full((20,20),230,dtype=np.uint8))
        self.assertLess(float(std.max()),1e-3)
        self.assertLess(float(eigen.max()),1e-9)
        self.assertGreater(float(mean.min()),.8)

    def test_huber_and_gross_residual_gate_are_axiswise(self):
        z=dict(n_edge=np.array([[1.,1.]]),n_used=np.array([[1.,1.]]),
               res_sum=np.array([[2.,1000.]]),uv=np.array([[[1.,1.],[3.,3.]]]),
               stereo_ok=np.array([[True,False]]),invd=np.array([[.1,.01]]),
               edges=np.array([[0,1,2,0,0,0,1],[1,1,1000,0,0,0,1]],dtype=float))
        maps=(np.zeros((4,4)),np.zeros((4,4)),np.zeros((4,4)))
        summary,points=describe(z,4,4,{0:maps})
        self.assertAlmostEqual(points[0]['huber_weight_sum'],1.5)
        self.assertAlmostEqual(points[0]['huber_quadratic_sum'],2.)
        self.assertEqual(points[1]['huber_weight_sum'],0)
        self.assertEqual(summary['low_texture']['ever_positive_points'],2)


if __name__=='__main__':unittest.main()
