import unittest
import numpy as np
from coordinate_image import Config, Evidence
from coordinate_factor import select_candidate, ImageHistory


def evidence():
    return Evidence(True,'test',np.array([14.,10.]),np.array([10.,10.]),
                    np.array([[10.,10.],[11.,10.],[12.,10.]]),np.array([0.,.02,.08]),np.array([1.,.98,.92]))


class FactorTests(unittest.TestCase):
    def test_depth_validity_input_is_not_mutated(self):
        depth=dict(rho=np.array([.5,.4,0.]),precision=np.array([100.,100.,100.]),valid=np.array([True,True,True]))
        select_candidate(evidence(),np.array([12.,10.]),np.ones(2),Config(),depth=depth,predicted_rho=.4)
        np.testing.assert_array_equal(depth['valid'],[True,True,True])
    def test_bad_geometry_cannot_move_a_point_outside_the_image_basin(self):
        e=evidence();out=select_candidate(e,np.array([100.,10.]),np.array([100.,100.]),Config())
        np.testing.assert_array_equal(out['xy'],[12.,10.])
        self.assertLessEqual(np.linalg.norm(out['xy']-e.image_xy),2.)
        np.testing.assert_array_equal(e.raw,[14.,10.])

    def test_missing_depth_cannot_win_by_removing_an_existing_factor(self):
        depth=dict(rho=np.array([.5,.4,0.]),precision=np.array([100.,100.,0.]),valid=np.array([True,True,False]))
        out=select_candidate(evidence(),np.array([12.,10.]),np.array([100.,100.]),Config(),
                             depth=depth,predicted_rho=.4)
        np.testing.assert_array_equal(out['xy'],[11.,10.]);self.assertTrue(out['depth_used'])
        disabled=select_candidate(evidence(),np.array([12.,10.]),np.array([100.,100.]),Config(),
                                  depth=depth,predicted_rho=.4,depth_multiplier=0.)
        np.testing.assert_array_equal(disabled['xy'],[12.,10.])

    def test_soft_confidence_multiplies_depth_cost_not_its_standard_deviation(self):
        e=evidence();e.raw=e.image_xy.copy();e.candidates=e.candidates[:1];e.costs=e.costs[:1];e.ncc=e.ncc[:1]
        depth=dict(rho=np.array([.5]),precision=np.array([100.]),valid=np.array([True]))
        out=select_candidate(e,np.array([10.,10.]),np.ones(2),Config(),depth=depth,predicted_rho=.4,depth_multiplier=.2)
        self.assertAlmostEqual(out['cost_depth'],.1)

    def test_history_uses_only_past_available_image_offsets_and_freezes_first_measurement(self):
        history=ImageHistory(Config(history_precision=1.))
        history.observe(7,1,np.array([2.,0.]),recorded_at=2)
        history.observe(7,2,np.array([4.,0.]),recorded_at=3)
        history.observe(7,9,np.array([100.,0.]),recorded_at=10)
        np.testing.assert_array_equal(history.predict(7,3,recorded_at=3),[3.,0.])
        self.assertIsNone(history.predict(7,2,recorded_at=3))
        history.observe(7,1,np.array([200.,0.]),recorded_at=11)
        np.testing.assert_array_equal(history.predict(7,3,recorded_at=11),[3.,0.])
        history.observe(8,1,np.array([9.,0.]),recorded_at=10)
        self.assertIsNone(history.predict(8,3,recorded_at=3))


if __name__=='__main__':unittest.main()
