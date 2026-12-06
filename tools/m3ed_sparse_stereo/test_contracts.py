"""Cheap behavioral checks: metric stereo, masks and weak/no observations."""
import numpy as np
from sparse_stereo import measure,choose

def test():
 rng=np.random.default_rng(42);L=rng.integers(0,256,(100,180),dtype=np.uint8);R=np.zeros_like(L);R[:,:-8]=L[:,8:]
 points=np.array([[60,30],[90,50],[120,70]])
 r,p,q=measure(L,R,points,60.,32.)
 assert (p>0).all();np.testing.assert_allclose(q['disparity'],8,atol=.05);np.testing.assert_allclose(r,9.5/60,atol=.001)
 nr=np.array([.1,.2,0.,0.]);nw=np.array([10.,10.,0.,0.]);sr=np.array([.11,0.,.3,0.]);sw=np.array([20.,0.,20.,0.])
 a,aw=choose('common_sgbm',nr,nw,sr,sw);b,bw=choose('common_sparse',nr,nw,sr,sw)
 np.testing.assert_array_equal(aw,bw);np.testing.assert_array_equal(aw>0,[True,False,False,False]);assert a[0]==.1 and b[0]==.11
 c,cw=choose('sparse_fill',nr,nw,sr,sw);assert c[2]==.3 and cw[2]>0
 blank=np.zeros_like(L);_,w,_=measure(blank,blank,points,60.,32.);assert not w.any()
 print('Contracts passed: stereo metric, reverse cycle, common masks/weights, missing-depth recovery and blank rejection')

if __name__=='__main__':test()
