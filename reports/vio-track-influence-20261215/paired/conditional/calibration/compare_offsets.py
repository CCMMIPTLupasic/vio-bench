from pathlib import Path
import numpy as np,zipfile,io,csv,sys
def trace(z,p):
 return np.loadtxt(io.BytesIO(z.read(p)))
def summarize(z):
 rows=[]
 for ds,base,control in [('m3ed',11,17),('sand',12,18),('ponds',13,19),('city',20,20)]:
  src=trace(z,f'c{base}/{ds}-singleMetricSix/offset.txt')
  for tag,amount in [('N1',-1.),('N05',-.5),('P05',.5),('P1',1.)]:
   for method in ['Metric','Add']:
    path=f'c{control}/{ds}-single{method}{tag}/offset.txt'
    if path not in z.namelist():continue
    q=trace(z,path)
    i,j,k=np.intersect1d(src[:,0],q[:,0],return_indices=True)
    mask=(i>=42)&(src[j,2]>=4)&(q[k,2]>=4)
    db=q[k[mask],1]-src[j[mask],1]
    rows.append(dict(ds=ds,stage=method,dx=amount,n=len(db),paired=len(i),delta_med=np.median(db),median_abs=np.median(abs(db+amount)),p90_abs=np.quantile(abs(db+amount),.90),median_support=np.median(q[:,4])))
 return rows
def rgb(z):
 rows=[]
 for ds,batch in [('grass2',21),('grass1',22),('rough',23)]:
  for model,step in [('Z',.10),('Inv',.01)]:
   base=f'c{batch}/{ds}-single'
   if base+model+'/offset.txt' not in z.namelist():continue
   src=trace(z,base+model+'/offset.txt')
   for tag,delta in [('P',step),('N',-step)]:
    path=base+'Auto'+model+tag+'/offset.txt'
    if path not in z.namelist():continue
    q=trace(z,path)
    assert np.array_equal(q[:,0],src[:,0])
    mask=(src[:,2]>=8)&(q[:,2]>=8)
    db=q[mask,1]-src[mask,1]
    rows.append(dict(ds=ds,model=model,step=delta,n=len(db),total=len(q),median_clean=np.median(src[:,1]),delta_med=np.median(db),median_abs=np.median(abs(db+delta)),p90_abs=np.quantile(abs(db+delta),.90)))
 return rows
if __name__=='__main__':
 with zipfile.ZipFile(sys.argv[1]) as z:
  for filename,f in [('offset_recovery.csv',summarize),('rgb_recovery.csv',rgb)]:
   rows=f(z)
   if rows:
    with open(filename,'w') as stream:
     w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
