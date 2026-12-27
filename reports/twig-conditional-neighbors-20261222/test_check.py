import numpy as np
from scipy.stats import t
from scipy.spatial.transform import Rotation
from scipy.optimize import check_grad
import pytest
from conditional import objective,nll
from geometry import derivatives
from whitening import whitener,shift_target
from location import correction
from modes import split

def test_density_and_gradient():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,4));y=rng.normal(size=80)
    b=rng.normal(size=5)*.4;w=np.ones(len(y))/len(y)
    np.testing.assert_allclose(nll(y,.75,2.4),-t.logpdf(y,2.4,scale=.75))
    f=lambda p:objective(p,x,y,w)
    assert check_grad(lambda p:f(p)[0],lambda p:f(p)[1],b)<1e-6

def test_epipolar_jacobian():
    rng=np.random.default_rng(15)
    x,y=[np.c_[rng.uniform(-.6,.6,(30,2)),np.ones(30)]for _ in range(2)]
    r=np.tile([.3,-.4,.15],(30,1))
    f=np.array([488.,527.])
    J,z,v=derivatives(x,y,r,f)
    def distance(d):
        line=np.cross(r+d[3:],Rotation.from_rotvec(d[:3]).apply(x))
        return -np.sum(line*y,axis=1)/np.linalg.norm(line[:,:2]/f,axis=1)
    h=1e-6
    numeric=np.column_stack([(distance(d)-distance(-d))/(2*h)for d in np.eye(6)*h])
    np.testing.assert_allclose(J,numeric,atol=2e-6)
    assert np.linalg.matrix_rank(J)==5
    np.testing.assert_allclose(np.linalg.norm(v,axis=1),1)
    a,b=split(z,J)
    np.testing.assert_allclose(a+b,z)
    np.testing.assert_allclose(J.T@b,0.,atol=1e-7)

def test_weights_normalized():
    s=np.array([[.2,1.],[2.,1.]])
    u=np.array([[1.,0.],[1.,0.]])
    W=whitener(s,u)
    np.testing.assert_allclose(np.mean(W**2,axis=0),np.eye(2))
    assert W[0,1,1]>W[1,1,1]
    np.testing.assert_allclose(W,whitener(s*[2,4],u))
    with pytest.raises(ValueError):whitener(-s,u)

def test_correction_and_projection():
    d=np.array([[0.,0.],[3.,5.],[90.,-20.]])
    fixed=correction(d,[.7,1.2])
    np.testing.assert_array_equal(fixed[0],0.)
    assert (np.linalg.norm(fixed,axis=1)<.84).all()
    from tools.native_joint.test_packet_scale import K,observations,trajectory
    p=trajectory(3)
    r=observations(p,np.eye(4),1.)
    out=shift_target(p,r,K,np.eye(4),1.,np.tile([1.,2.],(len(r),1)),True)
    np.testing.assert_allclose(out[:,4],r[:,4])
    np.testing.assert_allclose(out[:,5],r[:,5]-2.)
