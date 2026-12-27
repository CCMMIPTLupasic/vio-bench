"""Frozen depth and rotation: equal-budget effects of clustered versus diffuse point corruption."""
import numpy as np
from pathlib import Path
import sys,cv2,csv
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from concurrent.futures import ProcessPoolExecutor
from labels import d,write
sys.path.insert(0,str(d.parent.parent/'usage'))
from local_probe import CASES, Pair, estimate, fit_groups, initial_pose, metric_points, sensor_displacement, spread
from stabilized import refine,project_jacobian

def joint(X,uv,K,motion,C,weights,kernel):
 # IRLS quasi-likelihood: V = blockdiag[(2I + C_i)/w_i] + k(x_i,x_j) I.
 # Intentionally do not refit orientation, grouping, or the sparse depth support.
 pts=np.einsum('ij,kj->ki',motion[:3,:3],X)
 t=motion[:3,3].copy()
 cov=2*np.eye(2)+C
 precision=np.linalg.inv(cov)
 idx=np.arange(len(X))
 mask=weights>1.e-6
 if mask.sum()<3:return t
 pts=pts[mask];cov=cov[mask];precision=precision[mask];weights=weights[mask];uv=uv[mask]
 kernel=np.kron(kernel[np.ix_(mask,mask)],np.eye(2))
 k=np.arange(len(pts))
 for iteration in range(7):
  p,J=project_jacobian(pts,t,K)
  e=p-uv
  sq=np.einsum('ni,nij,nj->n',e,precision,e)
  w=6*weights/(4+sq)
  V=kernel.copy()
  V.reshape(len(k),2,len(k),2)[k,:,k,:]+=cov/w[:,None,None]
  A=J.reshape(-1,3)
  z=solve(V,A,assume_a='pos',check_finite=False)
  H=np.einsum('ni,nj->ij',A,z)
  step=np.linalg.solve(H+np.diag(1.e-7*(1+H.diagonal())),-np.einsum('ni,n->i',z,e.ravel()))
  if np.linalg.norm(step)<1.e-7:break
  if np.min(pts[:,2]+t[2]+step[2])<=.01:break
  t+=step
 return t

def trial(v):
 cv2.setNumThreads(1)
 K=v['K'];uv=v['xy'][-1]
 n=len(v['rho']);count=max(2,int(round(.20*n)))
 pair=Pair(v['source'],uv,v['rho'],v['P'],np.empty((0,3)),np.empty(0),1.)
 start,ok=initial_pose(pair,K)
 if not ok:return []
 X=metric_points(pair,K)
 w,_,split=fit_groups(pair,K,*v['shape'])
 if not split:w=np.ones(n)
 C=spread(v['xy'],v['visible'])
 T=estimate(X,uv,K,start,np.zeros_like(C),w,True)
 dist=cdist(v['source'],v['source'])
 kernel=np.exp(-.5*(dist/40.)**2)
 rng=np.random.default_rng([12016,CASES.index(v['ds']),v['k']])
 perm=rng.permutation(n)
 methods={'independent':np.zeros_like(kernel),'kernel':kernel*2.,'shuffled':kernel[np.ix_(perm,perm)]*2.,'diagonal':2.*np.eye(n)}
 result=[]
 dist_error=lambda t:1000*abs(sensor_displacement(T[:3,:3],t,v['lever'])-v['truth'])
 base={m:joint(X,uv,K,T,C,w,S) for m,S in methods.items()}
 for seed in range(20):
  center=rng.integers(n)
  chosen={'near':dist[center].argsort()[:count],'far':rng.permutation(n)[:count]}
  angle=rng.uniform(-np.pi,np.pi)
  common=np.tile([np.cos(angle),np.sin(angle)],(count,1))
  iid=rng.uniform(-np.pi,np.pi,count)
  noise={'common':common,'independent':np.c_[np.cos(iid),np.sin(iid)]}
  for where,ids in chosen.items():
   for how,dirs in noise.items():
    for px in (1,3,6):
     target=uv.copy();target[ids]+=px*dirs
     for m,S in methods.items():
      t=joint(X,target,K,T,C,w,S)
      result.append(dict(ds=v['ds'],k=v['k'],n=n,affected=count,seed=seed,mask=where,shift=how,px=px,method=m,impact_mm=1000*np.linalg.norm(t-base[m]),clean_mm=dist_error(base[m]),error_mm=dist_error(t),max_radius=float(dist[center,ids].max())))
 return result

def run():
 cases={}
 with np.load(d.parent/'threshold/samples.npz') as z:
  for field in z.files:
   ds,k,key=field.split('_')
   entry=cases.setdefault((ds,k),dict(ds=ds,k=int(k)))
   entry[key]=z[field]
 assert len(cases)==153
 with ProcessPoolExecutor(max_workers=3) as pool, (d/'perturbed.csv').open('w') as stream:
  w=None
  for i,rows in enumerate(pool.map(trial,cases.values())):
   if not rows:continue
   if w is None:
    w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n');w.writeheader()
   w.writerows(rows)
   if i%10==0:print('pairs processed',i+1,flush=True)
if __name__=='__main__':run()
