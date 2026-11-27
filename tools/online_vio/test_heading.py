import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from heading import OnlineHeading,midpoint,transform


def simulate(n):
    s=OnlineHeading(0.,np.eye(4),[0,1,0],warmup_s=.5)
    bias=np.array([.001,.002,-.003]);last=None;p=np.zeros(3);outputs=[];imu_index=0
    for k in range(n):
        t=k*.1
        while imu_index*.01<=t+1e-10:
            ti=imu_index*.01
            s.push_imu(ti,bias+(np.array([0,.1,0]) if ti>=.5 else 0));imu_index+=1
        r=Rotation.from_rotvec([0,.15*max(0,t-.5),0])
        if last is not None and t>.5:
            p+=midpoint(Rotation.from_matrix(last[:3,:3]),r).apply([0,0,.1])
        T=transform(r,p);out=s.update(t,last,T)
        if out is not None:outputs.append(out)
        last=T
    return s,outputs


class CausalityTests(unittest.TestCase):
    def test_prefix_is_unchanged_by_future_frames_and_imu(self):
        a,x=simulate(20);b,y=simulate(70)
        self.assertEqual(len(x),15)
        for xx,yy in zip(x,y):
            for mode in ('visual','heading','full_gyro'):
                np.testing.assert_array_equal(xx[mode],yy[mode])
        self.assertLess(b.peak_buffer_samples,20)

    def test_warmup_and_gyro_are_causal_and_correct(self):
        s,rows=simulate(30)
        self.assertAlmostEqual(rows[0]['t'],.5)
        self.assertEqual(s.bias_source,'first4s_stationary')
        np.testing.assert_allclose(s.bias,[.001,.002,-.003],atol=1e-14)
        expected=Rotation.from_rotvec([0,.1*(2.9-.5),0])
        self.assertLess((expected.inv()*Rotation.from_matrix(rows[-1]['full_gyro'][:3,:3])).magnitude(),1e-10)
        self.assertTrue(all(r['latest_imu_used']<=r['t']+1e-9 for r in rows))

    def test_future_imu_is_rejected(self):
        s=OnlineHeading(0,np.eye(4),[0,1,0])
        s.push_imu(.2,[0,0,0])
        with self.assertRaisesRegex(ValueError,'Causality'):s.update(.1,None,np.eye(4))




class EmissionTests(unittest.TestCase):
    def test_revised_ba_history_cannot_change_emitted_displacement(self):
        s = OnlineHeading(0., np.eye(4), [0, 1, 0], warmup_s=.2)
        pose = np.eye(4)
        for k in range(41):
            t = k / 100
            s.push_imu(t, np.zeros(3))
            if k % 10:
                continue
            pose[0, 3] = max(k - 20, 0) * .01
            revised = pose.copy()
            revised[0, 3] -= .002
            revised[:3, :3] = Rotation.from_rotvec([.05, 0, .1]).as_matrix()
            emitted = s.update(t, revised, pose)
            if emitted is not None:
                for name in ("heading", "full_gyro"):
                    np.testing.assert_allclose(emitted[name], pose, atol=1e-12)


if __name__=='__main__':unittest.main()
