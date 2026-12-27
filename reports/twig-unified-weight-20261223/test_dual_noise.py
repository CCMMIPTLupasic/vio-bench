import numpy as np
from tools.native_joint.dual_noise import scales,whitening,apply
from tools.native_joint.joint_packet import PacketNoise,_vision

def test_whiten():
    j=np.array([[3.,4.],[-1.,2.],[0.,0.]])
    u=np.array([.7,1.,2.])
    s=np.array([.6,.1,.4])
    W=whitening(j,u,s,.7)
    for A,x,y,z in zip(W,j,u,s):
        S=y*y*np.eye(2)+z*z*np.outer(x,x)
        np.testing.assert_allclose(A.T@S@A,.49*np.eye(2),atol=1.e-12)
    np.testing.assert_allclose(W[0]@[4.,-3.],[4.,-3.])
    assert np.linalg.norm(W[0]@j[0])<5

def test_empirical():
    x=np.zeros((3,14))
    x[:,7:10]=[[3,5,2],[3,2,2],[0,0,0]]
    u,s=scales(x,.7,'empirical')
    np.testing.assert_allclose(s,[2,0,0])
    np.testing.assert_allclose(u,np.hypot(.7,[3,3,0]))

def test_depth_jacobian():
    from scipy.spatial.transform import Rotation
    packet=np.zeros((3,8))
    packet[:,4:]=Rotation.from_rotvec([[0,0,0],[.04,.01,.03],[.1,0,.2]]).as_quat()
    packet[:,1:4]=[[0,0,0],[.2,.3,.1],[.3,.5,.5]]
    T=np.eye(4);T[:3,3]=[.03,-.02,.16]
    T[:3,:3]=Rotation.from_rotvec([.2,-.01,.07]).as_matrix()
    K=np.array([[300.,0,320],[0,310,200],[0,0,1]])
    x=np.zeros((2,14));x[:,:7]=[[0,1,325,400,320,220,.2],[2,1,100,210,90,201,.4]]
    x[:,13]=.01
    r=_vision(packet,x,K,T,1.14)[0]
    y=x.copy();y[:,6]+=1.e-4
    j=(_vision(packet,y,K,T,1.14)[0]-r)/1.e-4
    _,W=apply(packet,x,K,T,1.14,PacketNoise(),r,np.tile(np.eye(2),(2,1,1)),'sensor')
    np.testing.assert_allclose(W,whitening(j,np.full(2,.7),x[:,13],.7),atol=1.e-10)
