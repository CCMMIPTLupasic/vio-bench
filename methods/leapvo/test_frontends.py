import tempfile
from pathlib import Path
import unittest
import numpy as np
from frontends import balanced_points,MeasurementCache


class FrontendContractTests(unittest.TestCase):
    def test_empty_cells_do_not_create_measurements(self):
        points=np.array([[30,30,.9],[35,35,.8],[40,40,.7]])
        xy,valid,score=balanced_points(points,100,640,400)
        self.assertEqual(valid.sum(),3)
        self.assertEqual(xy.shape,(100,2));self.assertTrue(np.isfinite(xy).all())
        np.testing.assert_array_equal(score[~valid],0)

    def test_coverage_precedes_second_point_from_same_cell(self):
        p=np.array([[25,25,1.],[26,26,.99],[350,200,.2],[550,50,.1]])
        xy,valid,_=balanced_points(p,4,640,400)
        np.testing.assert_array_equal(xy[:3],p[[0,2,3],:2])
        self.assertTrue(valid.all())

    def test_invalid_border_and_nonfinite_points_are_excluded(self):
        p=np.array([[0,0,1.],[639,399,1.],[30,30,.1],[np.nan,40,1.]])
        _,valid,_=balanced_points(p,25,640,400)
        self.assertEqual(valid.sum(),1)

    def test_cache_rejects_different_inputs_and_preserves_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            ident={'data':'original','stride':3}
            w=MeasurementCache(temp,ident,True);xy=np.array([[123.25,44.5]],np.float32)
            w.save(3,xy=xy,valid=np.array([True]))
            r=MeasurementCache(temp,ident)
            np.testing.assert_array_equal(r.load(3)['xy'],xy)
            with self.assertRaises(ValueError):MeasurementCache(temp,{'data':'different','stride':3})
            self.assertFalse(list(Path(temp).glob('*.tmp')))


if __name__=='__main__':unittest.main()
