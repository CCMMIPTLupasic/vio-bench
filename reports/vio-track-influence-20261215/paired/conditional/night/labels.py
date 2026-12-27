"""Epipolar test set from timestamped, rectified observations. No GT in the frontend."""
import io,zipfile,sys,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial.distance import cdist
d=Path(__file__).absolute().parent

def write(file,rows):
 with open(d/file,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

def fresh(name='m3ed',source=None):
 with zipfile.ZipFile(source or (d/'obs.zip' if (d/'obs.zip').exists() else d/'first.zip')) as f:
  with np.load(io.BytesIO(f.read(f'n1/{name}-capture/fresh.npz'))) as z:
   return z['rows'].astype(float),z['K'],z['clock']

def label(name='m3ed'):
 if not (d/'ref.npz').is_file():
  sys.path.insert(0,str(d.parent.parent/'usage'))
  from forecast import reference
  cal,gt,_=reference(d.parents[3]/'vio-gpu-session-20261211','m3ed')
  np.savez_compressed(d/'ref.npz',gt=gt,T=cal['T_imu_rect'],K=[cal[k] for k in ('fx','fy','cx','cy')])
 if name=='m3ed':
  a,K,time=fresh()
  with np.load(d/'ref.npz') as z:
   gt,T=z['gt'],z['T']
   np.testing.assert_allclose(z['K'],K,atol=.0001)
 else:
  with np.load(d/(name+'-fresh.npz')) as z:
   a,K,time=z['rows'].astype(float),z['K'],z['clock']
  with np.load(d/(name+'.npz')) as z:
   gt,T,M=z['gt'],z['T'],z['K']
   np.testing.assert_allclose([M[0,0],M[1,1],M[0,2],M[1,2]],K,atol=.0001)
 xy=np.where((time>=gt[0,0])&(time<=gt[-1,0]))[0]
 valid=np.zeros(len(time),bool);valid[xy]=True
 p=np.broadcast_to(np.eye(4),(len(time),4,4)).copy()
 t=time[xy]
 p[xy,:3,:3]=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t).as_matrix()
 for k in range(3):p[xy,k,3]=np.interp(t,gt[:,0],gt[:,k+1])
 p=p@T
 inv=np.linalg.inv([[K[0],0,K[2]],[0,K[1],K[3]],[0,0,1]])
 i,j=a[:,:2].astype(int).T
 src=np.einsum('ij,kj->ik',np.c_[a[:,3:5],np.ones(len(a))],inv)
 rel=np.linalg.inv(p)[j]@p[i]
 n=np.einsum('ij,jk->ik',np.cross(rel[:,:3,3],np.einsum('ijk,ik->ij',rel[:,:3,:3],src)),inv)
 m=np.linalg.norm(n[:,:2],axis=1)
 mask=valid[i]&valid[j]&(np.linalg.norm(rel[:,:3,3],axis=1)>.02)&(m>1e-10)
 n=n[mask]/m[mask,None];u=a[mask]
 signed=(n[:,:2]*u[:,5:7]).sum(1)+n[:,2]
 np.savez_compressed(d/('labelled.npz' if name=='m3ed' else name+'-labelled.npz'),rows=u.astype(np.float32),signed=signed,normal=n[:,:2],time=time[j[mask]],index=np.flatnonzero(mask))
 print(len(a),len(u),np.percentile(abs(signed),[50,75,90,95,99]),np.mean(abs(signed)>2))
 for k in [1,3,5,7,9]:
  pick=u[:,1]-u[:,0]==k
  print(k,pick.sum(),np.mean(abs(signed[pick])>2),np.mean(abs(signed[pick])>5))

def groups(a):
 key=a[:,1].astype(np.int64)*100000+a[:,0].astype(np.int64)
 o=np.argsort(key,kind='stable')
 return np.split(o,np.flatnonzero(np.diff(key[o]))+1)

def ci(t,delta):
 g=np.floor(t/2).astype(int);g-=g.min()
 num=np.bincount(g,weights=delta);den=np.bincount(g)
 rng=np.random.default_rng(16);draw=rng.integers(len(den),size=(5000,len(den)))
 v=num[draw].sum(1)/np.maximum(den[draw].sum(1),1)
 return np.quantile(v,[.025,.975])

def neighbors(name='m3ed'):
 with np.load(d/('labelled.npz' if name=='m3ed' else name+'-labelled.npz')) as z:
  a,e,n,t=z['rows'].astype(float),z['signed'],z['normal'],z['time']
 b=(abs(e)>2)
 radius=np.linalg.norm(a[:,3:5]-[319.5,199.5],axis=1)
 flow=np.linalg.norm(a[:,3:5]-a[:,5:7],axis=1)
 q=np.digitize(a[:,7],[.5,.75,.85,.9,.95,.99,.99999])
 ids=groups(a)
 rows=[]
 for pos in ('source','target'):
  xy=a[:,3:5] if pos=='source' else a[:,5:7]
  out={(r,m):[] for r in (20,40,80) for m in ['q','q+location+flow']}
  for idx in ids:
   if len(idx)<3 or not b[idx].any():continue
   j=idx[b[idx]]
   dist=cdist(xy[j],xy[idx])
   dist[j[:,None]==idx[None,:]]=np.inf
   k=idx[dist.argmin(1)];nearest=dist.min(1)
   matched=(q[k,None]==q[idx])&np.isfinite(dist)
   tighter=matched&(abs(radius[k,None]-radius[idx])<55)&(abs(np.log1p(flow[k,None])-np.log1p(flow[idx]))<.45)
   cos=np.einsum('ij,kj->ik',n[j],n[idx])
   same=(e[j,None]*e[idx]*cos>0)
   for (r,match),v in out.items():
    c=(matched if match=='q' else tighter)&(dist>r)
    keep=(nearest<=r)&c.any(1)
    if not keep.any():continue
    agree=(e[j]*e[k]*(n[j]*n[k]).sum(1)>0)
    v.append(np.c_[t[j],b[k],(c&b[idx]).sum(1)/np.maximum(c.sum(1),1),b[k]&agree,(c&b[idx]&same).sum(1)/np.maximum(c.sum(1),1),a[k,7],a[j,1]][keep])
  for (r,m),v in out.items():
   allobs=np.vstack(v)
   for label_name,subset in [('all',allobs),('late',allobs[allobs[:,-1]>=600]),('trusted',allobs[allobs[:,5]>=.85])]:
    ts,near,control,agree,ac,_,_=subset.T
    lo,hi=ci(ts,near-control)
    row=dict(position=pos,px=r,matching=m,subset=label_name,n=len(ts),near=near.mean(),control=control.mean(),diff=(near-control).mean(),lo=lo,hi=hi,same=agree.mean(),same_control=ac.mean(),sign_given_bad=agree.sum()/near.sum(),control_sign_given_bad=ac.sum()/control.sum())
    rows.append(row)
    if r==20:print(pos,m,label_name,len(ts),np.round([row[k] for k in ('near','control','lo','hi','sign_given_bad','control_sign_given_bad')],4))
 write('neighbors.csv' if name=='m3ed' else name+'-neighbors.csv',rows)
if __name__=='__main__':label();neighbors()
