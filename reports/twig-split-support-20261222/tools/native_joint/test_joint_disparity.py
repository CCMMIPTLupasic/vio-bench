import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .joint_packet import JointStepper, PacketNoise, _vision
from .joint_disparity import JointDisparity
from .soft_disparity import SoftDisparity
from .test_packet_scale import K, trajectory, observations

@pytest.mark.parametrize('bias', [-.5,.5])
def test_triple_series(bias):
    tr=trajectory(41)
    state=JointStepper(K,np.eye(4),PacketNoise(ray_power=1.),tr[0],keep_covariance=True)
    state.model=JointDisparity(64.,'joint')
    for k in range(0,40,2):
        poses=tr[k:k+3]
        rows=observations(poses,np.eye(4),1.2)
        rows[:,6]+=(bias+.2*(rows[:,2]-320.)/500.)/64.
        rows.flags.writeable=False
        y,info=state.step(poses,Rotation.identity(3),rows)
        np.linalg.cholesky(state.covariance)
    np.testing.assert_allclose(state.model.mu,[bias,.2],atol=.055)
    assert abs(info[1]-1.2)<.01

def test_block_cov():
    m=JointDisparity(64.,'joint')
    Z=np.random.default_rng(42).normal(size=(50,12))
    N=np.einsum('ki,kj->ij',Z,Z)
    out=np.empty((10,10))
    m.marginalize(np.arange(12),N,out)
    np.testing.assert_allclose(np.linalg.inv(out), np.linalg.inv(N)[:10,:10],atol=1.e-12)
    np.testing.assert_array_equal(m.mu,[0,0])
    m.accept()
    np.testing.assert_array_equal(m.mu,[10,11])

def test_affine_jacobian():
    p=trajectory(3)
    p[:,4:]=Rotation.from_euler('y',[.01,.04,.06]).as_quat()
    T=np.eye(4)
    T[:3,3]=[.3,-.12,.04]
    rows=observations(p,T,1.15)
    m=JointDisparity(64.,'shared')
    r=_vision(p,rows,K,T,1.15)[0]
    _,H,_,_=m.augment(p,rows,K,T,1.15,PacketNoise(),r,np.zeros((len(rows),2,10)),np.eye(10),np.zeros(10))
    for j in range(2):
        m.mu=np.eye(2)[j]*1.e-4
        r1=_vision(p,m.predict(rows,K),K,T,1.15)[0]
        np.testing.assert_allclose((r1-r)/1.e-4,H[:,:,10+j],atol=1.e-8)

@pytest.mark.parametrize('method',['shrink','expect','sign'])
def test_limit_and_symmetry(method):
    m=SoftDisparity(64.,640,method)
    assert abs(m.common(K))<1.e-10
    m.theta[:]=[.3,.1]
    q=m.common(K)
    m.theta*=-1
    assert m.common(K)==pytest.approx(-q,abs=1.e-9)
    m.cov*=1.e-16
    assert m.common(K)==pytest.approx(-.3 if method=='sign' else -.3+.1*320.5/500,abs=1.e-6)
