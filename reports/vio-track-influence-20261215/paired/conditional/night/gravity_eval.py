from labels import d,write
from vertical import forward_rotation,options,replace,norm
from audit import read,measure
import numpy as np
import sys
def save(file):
 rows,_,data,_=read(d/file)
 seq=['m3ed','garden','rosario','winter','summer','park']
 with np.load(d/'acc.npz') as acc:
  result=[]
  for ds in seq:
   imu=np.load(d/(ds+'-imu.npz')); T=imu['T']
   gt,lever=[data[ds,'ref',k] for k in ('gt','lever')]
   t=data[ds,'balanced','p'][:,0]
   gyro=forward_rotation(t,imu['stamps'],imu['rates'],acc[ds])
   for key in ['balanced','capture','gate85','shared']:
    p=data[ds,key,'p'][:,:8]
    for m,rot in [('unchanged',np.zeros((len(p),3))),*options(p,gyro,T)]:
     a=replace(p,rot)
     v=measure(a,gt,lever)
     result.append(dict(ds=ds,source=key,method=m,ape_m=v['ape_m'],mean_mm=v['mean_2s']*1000,max_deg=np.degrees(norm(rot).max())))
 write('vertical.csv',result)
 for row in result:
  if row['source']=='gate85' and row['ds']=='m3ed':
   print(row['method'],*[round(q['ape_m'],4) for q in result if q['source']==row['source'] and q['method']==row['method']])
if __name__=='__main__':save(sys.argv[1])
