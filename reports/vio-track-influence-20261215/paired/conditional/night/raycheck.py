from labels import fresh,d,groups,write
from rays import rotations,check_pair
from predict import evaluate,features,auc
import numpy as np
def dataset(ds='m3ed'):
 a,K,clock=fresh(ds)
 base=d/(ds+'-imu.npz')
 if not base.exists():
  with np.load(d.parents[3]/'vio-window-study-20261212'/(ds+'.npz')) as z:
   np.savez_compressed(base,**{k:z[k] for k in ('stamps','rates','K','T')})
 with np.load(base) as z:
  M=z['K']
  np.testing.assert_allclose([M[0,0],M[1,1],M[0,2],M[1,2]],K,atol=.0002)
  R,gaps=rotations(clock,M,z['T'],z['stamps'],z['rates'])
 data=np.zeros((len(a),7))
 for idx in groups(a):
  if len(idx)<12:continue
  i,j=a[idx[0],:2].astype(int)
  if gaps[j]!=gaps[i]:continue
  data[idx]=check_pair(a[idx],M,R[j].T@R[i])
 assert np.isfinite(data).all()
 np.savez_compressed(d/(ds+'-rays.npz'),rays=data)
 return data
def forecast(data):
 with np.load(d/'labelled.npz') as z:
  a=z['rows'].astype(float); signed=z['signed'];x=data[z['index']];t=z['time']
 e=x[:,0]
 for q in [0,.85]:
  j=(a[:,7]>=q)&(t>=72)
  print('absolute',q,j.sum(),np.round([auc(abs(e[j]),abs(signed[j])>k) for k in (2,5)],4))
 base=features(a,[319.5,199.5])['individual']
 individual=np.c_[base,np.log1p(abs(e)),np.minimum(5.,abs(e)),x[:,6]]
 local=x[:,3:6]
 permuted=local.copy()
 rng=np.random.default_rng(16)
 for idx in groups(a):
  permuted[idx]=local[rng.permutation(idx)]
 models={'individual':base,'pair':individual,'shuffled':np.c_[individual,permuted],'rays+context':np.c_[individual,local]}
 write('ray-forecast.csv',evaluate(a,signed,models))
if __name__=='__main__':forecast(dataset())
