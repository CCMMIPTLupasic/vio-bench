"""Trajectory projections and absolute error after rigid SE(3) alignment."""
from audit import d,read,write
from tools.track_influence.trajectories import matches
import numpy as np
import sys
from scipy.spatial.transform import Rotation
def align(p,gt):
 x=p[:,1:4];y=gt[:,1:4]
 X=x-x.mean(0);Y=y-y.mean(0)
 R=Rotation.align_vectors(Y,X)[0]
 yhat=R.apply(X)+y.mean(0)
 return yhat,np.linalg.norm(yhat-y,axis=1)
def study(archive):
 rows,_,out,fail=read(d/archive,True)
 data={}
 for ds in ['m3ed','sand','ponds','sandCal','pondsCal','warm00','warm00Cal']:
  if (ds,'ref','gt') not in out:continue
  gt=out[ds,'ref','gt']
  assert np.linalg.norm(out[ds,'ref','lever'])<1.e-8
  for m in ['balanced','dualGuard','singleGuard']:
   if (ds,m,'p') not in out:continue
   p=out[ds,m,'p']
   i,j=matches(p[:,0],gt[:,0])
   x,e=align(p[i],gt[j])
   r=next(q for q in rows if q['ds']==ds and q['variant']==m)
   np.testing.assert_allclose(np.mean(e**2)**.5,r['ape_m'],atol=1.e-7)
   data[ds+'_'+m]=np.c_[p[i,0],x,e]
   data[ds+'_reference']=gt[j,:4]
 np.savez_compressed(d/'curves.npz',**data)
if __name__=='__main__':study(sys.argv[1])
