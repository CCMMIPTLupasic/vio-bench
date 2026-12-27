"""Resample whole transitions within recordings, then average the six recordings equally."""
from labels import d,write
import numpy as np,csv,collections
def run():
 x=collections.defaultdict(list)
 with open(d/'perturbed.csv') as f:
  for row in csv.DictReader(f):
   x[row['ds'],int(row['k']),int(row['px']),row['mask'],row['shift'],row['method']].append([float(row[k]) for k in ('impact_mm','clean_mm','error_mm')])
 allkeys=sorted(set(k[:2] for k in x))
 print('eligible',len(allkeys))
 assert all(len(v)==20 and np.isfinite(v).all() for v in x.values())
 cases=sorted(set(ds for ds,k in allkeys));assert len(cases)==6
 results=[];percase=[];comparisons=[]
 rng=np.random.default_rng(16)
 boot=[];avg=[]
 for ds in cases:
  idx=[i for i,k in enumerate(allkeys) if k[0]==ds]
  boot.append(rng.choice(idx,(4000,len(idx))))
  avg.append(idx)
 for px in (1,3,6):
  data={}
  for where in ('near','far'):
   for how in ('common','independent'):
    for method in ('independent','kernel','shuffled','diagonal'):
     a=np.array([np.mean(x[ds,k,px,where,how,method],axis=0) for ds,k in allkeys])
     data[where,how,method]=a
     m=np.mean([a[j].mean(0) for j in avg],axis=0)
     row=dict(px=px,mask=where,shift=how,method=method,impact_mm=m[0],clean_mm=m[1],error_mm=m[2])
     results.append(row)
     for ds,j in zip(cases,avg):
      v=a[j].mean(0);percase.append(dict(row,ds=ds,pairs=len(j),impact_mm=v[0],clean_mm=v[1],error_mm=v[2]))
  for A,B in [(('near','common','independent'),config) for config in [('near','independent','independent'),('far','common','independent'),('near','common','kernel')]]+[(('near','common',m),('near','common','kernel')) for m in ['shuffled','diagonal']]:
   diff=data[A]-data[B]
   means=np.mean([diff[j].mean(0) for j in avg],0)
   low,high=np.quantile(np.mean([diff[j].mean(1) for j in boot],0),[.025,.975],axis=0)
   for k,key in enumerate(['impact_mm','clean_mm','error_mm']):
    comparisons.append(dict(px=px,A='/'.join(A),B='/'.join(B),metric=key,difference=means[k],low=low[k],high=high[k]))
   if px==3:print(A,B,np.round(np.stack((means,low,high))[:,0],3))
 write('local.csv',results);write('local_ds.csv',percase);write('local_diff.csv',comparisons)
if __name__=='__main__':run()
