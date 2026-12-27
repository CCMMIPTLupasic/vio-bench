from labels import fresh,d,write
from raycheck import dataset
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(name):
 a,K,clock=fresh(name)
 v=dataset(name)
 output=[]
 for mask in ['all','short','long']:
  age=(a[:,1]-a[:,0])
  j={'all':age>0,'short':age==1,'long':age>=5}[mask]
  e=np.abs(v[j,0]);q=a[j,7];valid=np.linalg.norm(v[j,1:3],axis=1)>.1
  w=a[j,-1]
  assert np.all(np.isfinite(v))
  m=a[j,11]>0
  output.append(dict(ds=name,age=mask,n=len(e),covered=valid.mean(),gate=(q<.85).mean(),r2=(e>=2).mean(),r5=(e>=5).mean(),both=((e>=2)&(q<.85)).mean(),extra=((e>=2)&(q>=.85)).mean(),corrected=(v[j,4]>1).mean(),active_rate=m.mean(),extra_weight=w[(e>=2)&(q>=.85)].sum()/w.sum(),motion=a[j,11].mean(),depth=a[j,16].mean(),history=a[j,10].mean()))
 return output
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3) as pool:
  rows=[r for group in pool.map(one,['m3ed','garden','park','rosario','winter','summer']) for r in group]
 write('ray_stats.csv',rows)
 for r in rows[::3]:print(r['ds'],r['n'],*[round(r[k],4) for k in ('covered','gate','r2','extra','extra_weight')])
