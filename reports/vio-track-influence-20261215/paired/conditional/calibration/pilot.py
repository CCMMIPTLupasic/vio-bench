import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'../night')
from labels import fresh,groups
from rays import rotations
from bias_tracks import ray_fit,robust,relative_rotation
styles=['response','mid','deming','reverse']
def pairs(name):
 if name=='m3ed':a,_,t=fresh()
 else:z=np.load('../night/'+name+'-fresh.npz');a=z['rows'].astype(float);t=z['clock']
 f='../night/'+('m3ed-imu' if name=='m3ed' else name)+'.npz'
 z=np.load(f);K,T,stamps,omega=[z[k] for k in ['K','T','stamps','rates']]
 d=np.load('../night/'+name+'-disparity.npy')
 rot,g=rotations(t,K,T,stamps,omega)
 for ids in groups(a):
  i,j=a[ids[0],:2].astype(int)
  if g[j]!=g[i] or len(ids)<12:continue
  R=rot[j].T@rot[i]
  r=relative_rotation(t[i],t[j],stamps,omega,T)
  if r is not None:np.testing.assert_allclose(r,R,atol=1.e-7)
  p=ray_fit(a[ids,3:5],a[ids,5:7],a[ids,7],d[ids],K,R)
  if p is not None:yield t[j],p
for name in 'm3ed sand ponds'.split():
 data=[]
 for t,p in pairs(name):
  v=[robust(*p[:3],s) for s in styles]
  data.append([t,*np.array(v)[:,0],v[1][1]])
 a=np.array(data);np.savetxt(name+'-fit.csv',a,delimiter=',')
 print(name,a.shape,np.round(np.nanmedian(a,axis=0),3))
 for cut in [5,10,20,30,50,100]:
  m=a[:,0]<cut
  if m.any():print(cut,m.sum(),np.round(np.nanmedian(a[m,1:5],axis=0),2))
