import tempfile
from pathlib import Path
import unittest
import numpy as np
from ba_audit import BARecorder,normal_system,replay


def example():
    rng=np.random.default_rng(9)
    return dict(ii=np.array([0,0,1,1,0,1]),jj=np.array([1,2,2,2,1,2]),
                kk=np.array([10,11,10,11,10,11]),point_ids=np.array([10,11]),
                Ji=rng.normal(size=(6,2,6)),Jj=rng.normal(size=(6,2,6)),
                Jz=rng.normal(size=(6,2,1)),effective_weights=rng.uniform(.2,1,size=(6,2)),
                residual=rng.normal(size=(6,2)),point_uvrho=np.array([[1,2,.2],[3,4,.3]]),
                depth_prior_weight=np.array([2.,3.]),depth_prior=np.array([.21,.28]),
                n_poses=3,fixedp=1,lmbda=1e-4,ep=10,lm=1e-4,gyro_prior=False)


class BAReplayTests(unittest.TestCase):
    def test_visual_replay_refuses_joint_imu_snapshot(self):
        s=example();s['joint_imu']=True
        with self.assertRaisesRegex(ValueError,'joint IMU'):replay(s)

    def test_schur_matches_full_joint_normal_system(self):
        s=example();q=normal_system(s);out=replay(s)
        joint=np.block([[q['H']+np.diag(q['regularizer']),q['E']],
                        [q['E'].T,np.diag(q['C'])]])
        direct=np.linalg.solve(joint,np.r_[q['g'],q['z']])
        np.testing.assert_allclose(out['delta_pose'].ravel(),direct[:12],atol=1e-12)
        np.testing.assert_allclose(out['delta_depth'],direct[12:],atol=1e-12)

    def test_removing_zero_weight_points_cannot_change_pose(self):
        s=example();s['effective_weights'][s['kk']==11]=0
        np.testing.assert_array_equal(replay(s)['delta_pose'],replay(s,[11])['delta_pose'])

    def test_recorder_off_is_noop_and_last_iteration_replaces(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'snapshots';rec=BARecorder(p,0);rec.record(4,foo=[1]);self.assertFalse(p.exists())
            rec=BARecorder(p,4);rec.record(3,foo=[1]);self.assertFalse(p.exists())
            rec.record(4,foo=[1]);rec.record(4,foo=[2]);s=np.load(p/'window_000004.npz')
            self.assertEqual(int(s['revision']),2);self.assertEqual(int(s['foo'][0]),2)


if __name__=='__main__':unittest.main()
