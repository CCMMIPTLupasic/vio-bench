import numpy as np
from scipy.special import ndtr
from tools.native_joint.conditional import adjust,margin
from tools.native_joint.joint_packet import PacketNoise,_support

def test_conditional_derivatives():
    e=np.linspace(-12,4,50)
    for shift in (.1,1.,4.):
        for method in ('moment','quantile'):
            f,der=adjust(e,shift,method)
            num=(adjust(e+.00001,shift,method)[0]-adjust(e-.00001,shift,method)[0])/.00002
            np.testing.assert_allclose(der,num,atol=2.e-6,rtol=2.e-5)
            if method=='quantile':
                np.testing.assert_allclose(ndtr(f),ndtr(e)/ndtr(e+shift),atol=2.e-12)
def test_no_selection_limit():
    x=np.linspace(-6.,4.,100)
    for mode in ('moment','quantile'):
        y,d=adjust(x,50,mode)
        np.testing.assert_allclose(y,x,atol=1.e-10)
        np.testing.assert_allclose(d,1.,atol=1.e-10)

def test_leave_one_out_threshold():
    parallax=np.array([9.,11.,12.,13.,14.,39.])
    noise=PacketNoise(preferred_tracks=3,min_tracks=2)
    epi=np.zeros_like(parallax)
    rat=np.ones_like(epi)
    keep,n=_support(rat,parallax,epi,noise)
    assert n==3
    np.testing.assert_allclose(margin(keep,rat,parallax,epi,noise),[1.,2.,27.])
    parallax+=15
    keep,n=_support(rat,parallax,epi,noise)
    # All other candidates also pass the 20 px cap.
    np.testing.assert_allclose(margin(keep,rat,parallax,epi,noise),parallax-20.)

def test_threshold_equivalence_randomized():
    rng=np.random.default_rng(42)
    noise=PacketNoise(preferred_tracks=32)
    for n in [20,32,33,50,100,500]:
        y=rng.uniform(3.,35.,n)
        r=np.ones(n)
        ep=np.zeros(n)
        keep,_=_support(r,y,ep,noise)
        cut=y[keep]-margin(keep,r,y,ep,noise)
        for k,t in zip(np.flatnonzero(keep),cut):
            for inc in [-1.e-6,1.e-6]:
                yy=y.copy()
                yy[k]=t+inc
                rr=r.copy()
                rr[k]=yy[k]/y[k]
                assert bool(_support(rr,yy,ep,noise)[0][k])==(inc>0)
