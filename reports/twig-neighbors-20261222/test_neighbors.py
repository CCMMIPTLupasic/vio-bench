import numpy as np
from neighbors import dense,existing,multiplier
from stencil import OFF

def test_local_affine_and_wrong_match():
    z=np.zeros((3,21));z[:,10:15]=1
    d=OFF@np.array([[.2,.1],[-.3,.01]])
    z[:,:10]=d.ravel()
    z[1,2:10]+=np.tile([3.,4.],4)
    z[2,11:15]=[1,0,0,1]
    result=dense(z)
    np.testing.assert_allclose(result[0],[0.,0.,0.,2.],atol=1.e-6)
    np.testing.assert_allclose(result[1],[5.,5.,5.,2.],atol=1.e-6)
    assert np.isnan(result[2,1]) and multiplier(result[2,1])==1.

def test_reuse_excludes_self_and_far():
    x=np.array([[0,1,1.,2.,3.,5.,.3],[1,0,3.,5.,2.,1.,.3],[1,0,9.,5.,7.,2.,.3],
                [1,0,3.,11.,1.,8.,.3],[1,0,25.,20.,20.,14.,.3]])
    assert existing(x)[0]==0.
    assert np.isnan(existing(x[[0,1,2,4]])[0])

def test_real_grove_point():
    from stencil import reverse_support
    import cv2
    a,b=[cv2.imread('inputs/Grove3'+str(i)+'.png',0)for i in [0,1]]
    x=np.array([[0,1,390.,312.,396.64426,317.617]])
    w,h=reverse_support(a,b,x)
    assert h[0,3]==2 and abs(h[0,1]-2.697)<.02
    assert 0<w[0]<.1
    assert not len(reverse_support(a,b,x[:0])[0])
