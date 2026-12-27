"""Diagnostic replacement of orientation / step length on reference-supported intervals only."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from labels import d,write
from audit import read
import sys
def rigid(x,y):
 a=x-x.mean(0);b=y-y.mean(0)
 R=Rotation.align_vectors(b,a)[0]
 return np.sqrt(np.mean(np.sum((R.apply(a)-b)**2,axis=1)))
def norm(x):return np.linalg.norm(x,axis=1)
def integrate(deltas):return np.cumsum(np.vstack([np.zeros((1,3)),deltas]),axis=0)
def evaluate(poses,gt,ref):
 t=poses[:,0]
 mask=(t>=gt[0,0])&(t<=gt[-1,0])
 t=t[mask]
 y=np.stack([np.interp(t,gt[:,0],gt[:,k]) for k in range(1,4)],axis=1)
 G=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t)
 R=Rotation.from_quat(poses[mask,4:8])
 x=poses[mask,1:4]
 D=np.diff(x,axis=0);Dgt=np.diff(y,axis=0)
 l=norm(D);g=norm(Dgt)
 Dbody=R[:-1].inv().apply(D)
 def scaled(d):return d*(g/np.maximum(l,1e-10))[:,None]
 def ape(Z):return rigid(integrate(Z),y)
 def mid(R):return R[:-1]*Rotation.from_rotvec(.5*(R[:-1].inv()*R[1:]).as_rotvec())
 pred=G[:-1].apply(Dbody)
 A=Rotation.from_quat(ref[mask,4:8])
 Astep=np.diff(ref[mask,1:4],axis=0)
 bodyA=A[:-1].inv().apply(Astep)
 sat=(g>.2)&(l>.2)
 on=G[:-1].inv().apply(Dgt)
 direction=np.degrees(np.arccos(np.clip(np.sum(Dbody[sat]*on[sat],1)/(l[sat]*g[sat]),-1,1)))
 dtrot=np.degrees(((R[:-1].inv()*R[1:]).inv()*(G[:-1].inv()*G[1:])).magnitude())
 return dict(n=len(t),ape=rigid(x,y),gt_R=ape(pred),gt_mid=ape(mid(G).apply(mid(R).inv().apply(D))),gt_L=ape(scaled(D)),gt_RL=ape(scaled(pred)),ref_R=ape(A[:-1].apply(Dbody)),ref_direction=ape(Astep*(l/np.maximum(norm(Astep),1.e-10))[:,None]),ref_length=ape(D*(norm(Astep)/np.maximum(l,1e-10))[:,None]),length_bias_mm=(l-g).mean()*1000,distance=norm(D).sum(),truth=g.sum(),mean_heading_deg=direction.mean(),rotation_p95_deg=np.percentile(dtrot,95),mean_raw_mm=abs(l-g).mean()*1000)
def run(file):
 rows,_,data,_=read(d/file)
 ref=data['m3ed','capture','p'];gt=data['m3ed','ref','gt']
 results=[]
 for (ds,m,key),p in data.items():
  if ds!='m3ed' or key not in ('p','b'):continue
  res=dict(mode=m,stream=key,**evaluate(p,gt,ref))
  results.append(res)
  if key=='p' or (m in ('gate85','shared','raysoft') and key=='b'):
   print(m,key,*[round(res[k],4) for k in ('ape','gt_R','gt_L','gt_RL','ref_direction','ref_length','length_bias_mm','mean_heading_deg')])
 write('diagnosis.csv',results)
if __name__=='__main__':run(sys.argv[1])
