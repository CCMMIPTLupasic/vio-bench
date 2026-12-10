import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from .gyro import Gyro, heading, heading_residual


def test_full_3d_integration_and_gain_bias_correction():
    t=np.arange(0,1.001,.01);true=np.array([.2,-.1,.3]);b=np.array([.01,-.02,.03]);gain=.04
    g=Gyro(t,np.tile(true*(1+gain)+b,(len(t),1)),.03)
    mat,latest=g.integrate(0,1,b,gain)
    assert np.allclose(mat,R.from_rotvec(true).as_matrix(),atol=1e-10)
    assert latest<=1


def test_future_rates_do_not_change_integral():
    t=np.arange(0,2.01,.01);w=np.zeros((len(t),3));w[t>1]=100
    one=Gyro(t,w,.03).integrate(0,1,np.zeros(3),0)[0]
    assert np.allclose(one,np.eye(3))
    with pytest.raises(ValueError):Gyro([0,.5,1],np.zeros((3,3)),.03).integrate(0,1,np.zeros(3),0)
    with pytest.raises(ValueError):Gyro(t,w,.03).integrate(0,1,np.zeros(3),-1)


def test_heading_factor_is_projected_body_forward_under_tilt():
    rb=R.from_euler('xyz',[.6,.3,.2]).as_matrix();delta=R.from_rotvec([.05,-.03,.1]).as_matrix()
    rbc=R.from_euler('x',.4).as_matrix()
    assert abs(heading_residual(rb@rbc,rb@delta@rbc,delta,rbc,[0,0,1],[1,0,0]))<1e-10
    with pytest.raises(ValueError,match='heading'):heading(R.from_euler('y',np.pi/2).as_matrix(),[0,0,1],[1,0,0])
