import unittest
import cv2
import numpy as np
from coordinate_image import Config, image_evidence, load_config


def scene(shift=(4.,-3.),brightness=False):
    rng=np.random.default_rng(42)
    a=cv2.GaussianBlur(rng.integers(40,190,(112,112),dtype=np.uint8),(3,3),.6)
    b=cv2.warpAffine(a,np.array([[1.,0,shift[0]],[0,1.,shift[1]]]),(112,112))
    if brightness:b=np.clip(b.astype(float)*1.12+12,0,255).astype(np.uint8)
    return a,b


class ImageTests(unittest.TestCase):
    def test_equal_nearby_disconnected_peaks_do_not_pass_uniqueness(self):
        rng=np.random.default_rng(4)
        a=rng.integers(10,230,(112,112),dtype=np.uint8);b=a.copy()
        period=rng.integers(40,200,(11,2),dtype=np.uint8)
        a[50:61,50:61]=np.tile(period,(1,6))[:,:11]
        b[50:61,50:63]=np.tile(period,(1,7))[:,:13]
        result=image_evidence(a,b,np.array([55.,55.]),np.array([55.,55.]),Config())
        self.assertFalse(result.usable)

    def test_known_shift_and_brightness_yield_bounded_image_measurement(self):
        a,b=scene(brightness=True);anchor=np.array([55.,55.]);raw=np.array([62.,50.])
        e=image_evidence(a,b,anchor,raw,Config(search_radius=12))
        self.assertTrue(e.usable,e.reason)
        np.testing.assert_allclose(e.image_xy,[59.,52.],atol=.25)
        self.assertTrue((np.linalg.norm(e.candidates-raw,axis=1)<=12+1e-6).all())
        self.assertTrue((np.linalg.norm(e.candidates-e.image_xy,axis=1)<=2+1e-6).all())
        np.testing.assert_array_equal(raw,[62.,50.])

    def test_flat_edge_and_repeated_patterns_cannot_certify_a_correction(self):
        cfg=Config(search_radius=12)
        flat=np.full((112,112),100,np.uint8)
        edge=np.tile(np.clip(np.arange(112)*3,0,255).astype(np.uint8),(112,1))
        yy,xx=np.indices((112,112));repeated=(((xx//4+yy//4)%2)*120+50).astype(np.uint8)
        for a in (flat,edge,repeated):
            e=image_evidence(a,a,np.array([55.,55.]),np.array([57.,55.]),cfg)
            self.assertFalse(e.usable)

    def test_border_and_unknown_config_fail_without_image_fabrication(self):
        a,b=scene();e=image_evidence(a,b,np.array([2.,2.]),np.array([6.,2.]),Config())
        self.assertFalse(e.usable)
        with self.assertRaises(ValueError):load_config({'search_raduis':20})
        for value in (float('nan'),-1,0):
            with self.assertRaises(ValueError):Config(photo_weight=value)


if __name__=='__main__':unittest.main()
