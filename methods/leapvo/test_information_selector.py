import unittest
import numpy as np
from information_selector import point_schur_blocks,choose_tracks
from ba_audit import normal_system
from test_ba_audit import example


class InformationSelectorTests(unittest.TestCase):
    def test_individual_blocks_sum_to_actual_pose_schur(self):
        s=example();q=normal_system(s)
        h=point_schur_blocks(s['ii'],s['jj'],s['kk'],s['point_ids'],s['Ji'],s['Jj'],s['Jz'],
            s['effective_weights'],s['n_poses'],s['fixedp'],s['depth_prior_weight'],s['lmbda'])
        np.testing.assert_allclose(h.sum(0),q['S'],atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(h).min(),-1e-10)

    def test_complementary_constraints_beat_repeated_direction(self):
        h=np.zeros((3,6,6));h[0,0,0]=10;h[1,0,0]=9;h[2,1,1]=2
        ids,_=choose_tracks(h,[0,1,2],patches_per_frame=100,per_frame=2,candidates_per_step=3)
        self.assertEqual(set(ids),{0,2})

    def test_random_and_information_match_counts_and_do_not_fill_zero_blocks(self):
        h=np.repeat(np.eye(6)[None],7,axis=0);h[-1]=0;ids=np.array([0,1,2,100,101,102,200])
        results=[]
        for mode in ('information','random'):
            chosen,_=choose_tracks(h,ids,per_frame=2,mode=mode,seed=9)
            self.assertEqual(len(chosen),4);self.assertNotIn(200,chosen)
            self.assertEqual(int(np.sum(chosen<100)),2);results.append(chosen)
        again,_=choose_tracks(h,ids,per_frame=2,mode='information',seed=9)
        np.testing.assert_array_equal(results[0],again)


if __name__=='__main__':unittest.main()
