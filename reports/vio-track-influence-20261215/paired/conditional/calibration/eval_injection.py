import numpy as np,sys
from metric_offset import solve_pair
from rgbd_eval import data
def gather(name):
 records=[]
 for i,j,R,K,A,B,r,s in data(name):
  if j-i!=1:continue
  row=[i]
  for model in ['z','inverse']:
   unit=.10 if model=='z' else .01
   for perturb in [0.,unit,-unit]:
    d=r+perturb if model=='inverse' else r/(1.+r*perturb)
    p=solve_pair(A,B,d,K,R,model=model,correct_rotation=True,parallax=3.,min_points=15)
    row.append(np.nan if not p else p[0])
  records.append(row)
 a=np.array(records)
 np.savetxt(name+'-z.csv',a,delimiter=',')
 for col in (1,4):
  b=a[:,col:col+3]
  print(name,col,np.isfinite(b).sum(0),'median',np.nanmedian(b,axis=0).round(5),'response',np.nanmedian(b-b[:,0:1],axis=0).round(5),'spread',np.nanpercentile(b[:,0],[10,90]).round(5))
if __name__=='__main__':
 for n in sys.argv[1:]:gather(n)
