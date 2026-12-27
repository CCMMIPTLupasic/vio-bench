import numpy as np
from scipy.spatial.transform import Rotation
from metric_offset import solve_pair, OnlineOffset
def case(b=1.1,t=(.07,.08,-1.),fixed=False):
 rng=np.random.default_rng(16)
 K=np.array([[520.,0,320],[0,520,200],[0,0,1.]])
 X=rng.uniform(-.3,.3,(250,2));A=X*520+K[:2,2]
 d=np.full(250,6.) if fixed else rng.uniform(4.,15.,250)
 R=Rotation.from_rotvec([.01,-.02,.04]).as_matrix()
 Y=np.c_[X,np.ones(len(X))]@R.T+np.outer(d/64.,t)
 B=520*(Y[:,:2]/Y[:,2:])+K[:2,2]
 return A,B,d-b,K,R
def test_bias():
 for s in [-1,0.,.4,1.3,2.4]:
  q=case(b=s)
  for use in (False,True):
   b,h=solve_pair(*q,correct_rotation=use)
   assert abs(s-b)<1.e-5 and h>0
def test_degenerate():
 assert solve_pair(*case(fixed=True)) is None
 assert solve_pair(*case(t=(0.,0.,0.))) is None
def test_hold():
 u=OnlineOffset(minimum=2,horizon=2.)
 assert u.update(2.,[(1.,.4)])==0
 assert u.update(3.,[(1.2,.1)])==1.1
 assert u.update(6.,[None])==1.1 and not u.history
 assert u.update(7.,[(2.,.1)])==1.1
 assert u.update(8.,[(2.,.1)])==2.
def test_outlier():
 rng=np.random.default_rng(55)
 A,B,d,K,R=case()
 B+=rng.normal(0,.15,B.shape); d+=rng.normal(0,.12,d.shape)
 d[::9]+=7
 b,_=solve_pair(A,B,d,K,R)
 assert abs(b-1.1)<.25
