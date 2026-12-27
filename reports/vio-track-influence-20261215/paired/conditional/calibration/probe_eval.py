import numpy as np,zipfile,io,sys
from rotation import vertical,shift
from bias_tracks import robust
def evaluate(name,f):
 with zipfile.ZipFile(f) as z:
  a=np.load(io.BytesIO(z.read('probe'+name+'/'+name+'.npz')))
  K=a['K'];flow=a['flow'].astype(float);stereo=a['stereo'].astype(float)
 print(name,flow.shape,stereo.shape)
 t,u,v,d,lx,ly=stereo.T
 x=(u-lx-K[0,2])/K[0,0];y=(v-K[1,2])/K[1,1]
 for b in [1,2,4,8]:
  m=(abs(ly)<1.5)&(abs(lx-d)<1)&(d>b)
  fit=vertical(x[m],y[m],lx[m],ly[m])
  print('vert',b,m.sum(),fit.round(3),round(np.median(shift(x[m],y[m],lx[m],fit)),2))
 for lo in [.5,2.,3.]:
  for par in [4,10]:
   values=[]
   for rows in np.split(flow,np.where(np.diff(flow[:,0])!=0)[0]+1):
    _,_,_,_,_,d,x,e,p,l=rows.T
    valid=(abs(e)<1.5)&(p>par)&(x>0)&(d>=lo)&(d<48)
    if valid.sum()<12 or np.ptp(np.percentile(d[valid],[20,80]))<2.:continue
    values.append([rows[0,0]]+[robust(x[valid],d[valid],l[valid],s)[0] for s in ['response','mid','deming','reverse']])
   if values:
    a=np.asarray(values)
    print(lo,par,len(values),np.round(np.nanmedian(a[:,1:],axis=0),2),np.round(np.nanmedian(a[:50,1:],axis=0),2))
for n in sys.argv[2:]:evaluate(n,sys.argv[1])
