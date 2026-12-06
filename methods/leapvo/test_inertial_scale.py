import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from inertial_scale import constraints,fit_scale,GRAVITY


class InertialScaleTests(unittest.TestCase):
    def test_accelerating_synthetic_recovers_scale_with_metric_camera_lever(self):
        t=np.arange(0,40.001,.01)
        p=np.column_stack([2*np.sin(.4*t),np.sin(.7*t),.2*np.sin(.3*t)])
        accel=np.column_stack([-.32*np.sin(.4*t),-.49*np.sin(.7*t),-.018*np.sin(.3*t)])
        r=Rotation.from_euler('xyz',np.column_stack([.05*np.sin(.2*t),.04*np.sin(.3*t),.3*np.sin(.1*t)]))
        arm=np.array([.2,-.1,.15]);pc=p+r.apply(arm)
        expected=1.17;visual=pc/expected;bias=np.array([.04,-.025,.03])
        am=r.inv().apply(accel-np.array([0,0,-GRAVITY]))+bias
        imu=np.column_stack([t,am])
        A,b,_=constraints(t,visual,r.as_quat(),arm,imu,1.)
        result=fit_scale(A,b)
        self.assertAlmostEqual(result['scale'],expected,delta=.012)
        self.assertGreater(result['scale_excitation_fraction'],.1)

    def test_constant_speed_has_no_scale_excitation(self):
        t=np.arange(0,20.001,.01);pc=np.column_stack([t,np.zeros_like(t),np.zeros_like(t)])
        q=Rotation.identity(len(t)).as_quat();imu=np.column_stack([t,np.zeros_like(t),np.zeros_like(t),np.full_like(t,GRAVITY)])
        A,b,_=constraints(t,pc,q,np.zeros(3),imu,1.)
        result=fit_scale(A,b)
        self.assertAlmostEqual(result['data_only_scale_information'],0.,places=10)


if __name__=='__main__':unittest.main()
