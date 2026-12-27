"""Frame-balanced validation. Diagnostics are disconnected from live inference."""
import numpy as np,zipfile,io,csv,sys
from check_depth import read
from external_bias import triangulate
routes={'m3ed':('depthTree.zip','lidarA',11),'sand':('depthSand.zip','lidarB',12),'ponds':('depthPonds.zip','lidarC',13),'city':('depthCity.zip','lidarD',20)}
def score(ds,archive,save=False):
 zfile,tag,c=routes[ds]
 _,a,fb=read(zfile,tag)
 x,y,d,g,support,spread,lx,ly,ok,k,dt=a
 valid=(support>=5)&(spread<1.10)
 u,v,d,g,k=[w[valid].astype(float) for w in [x,y,d,g,k]]
 k=k.astype(int)
 corrections={'raw':np.zeros_like(k,dtype=float),'fixed':np.full(len(k),1.5)}
 if ds!='city':
  with zipfile.ZipFile('external.zip') as f:
   a=np.load(io.BytesIO(f.read('tesoB/'+ds+'.npz')))
   h=a['history'];K=a['K']
  corrections['TESO']=triangulate(u,v,d,K,h[k,2:11].reshape(-1,3,3),h[k,11:])-d
 with zipfile.ZipFile(archive) as f:
  for mode in ['Six','Rot','Forward','One','Mid','Long','Three']:
   path=f'c{c}/{ds}-singleMetric{mode}/offset.txt'
   if path not in f.namelist():continue
   b=np.loadtxt(io.BytesIO(f.read(path)))
   assert np.all(np.diff(b[:,0])>0)
   # Most recently available update at the acquisition time, no interpolation.
   ix=np.searchsorted(b[:,0],k,side='right')-1
   corrections[mode]=np.where(ix>=0,b[ix,1],0.)
 records=[]
 out={}
 for name,b in corrections.items():
  delta=g-d-b
  z=np.abs(g/np.maximum(d+b,.01)-1.)
  ordered=np.split(np.c_[k,delta,b,z,g-d],np.flatnonzero(np.diff(k))+1)
  data=[]
  for chunk in ordered:
   tick=chunk[0,0]
   if len(chunk)<10:continue
   data.append([tick,np.median(chunk[:,4]),np.median(chunk[:,2]),np.median(np.abs(chunk[:,1])),np.median(chunk[:,3]),len(chunk)])
  a=np.array(data);out[name]=a
  r=dict(ds=ds,mode=name,frames=len(data),median_correction=np.median(a[:,2]),median_target=np.median(a[:,1]),bias_mae=np.mean(np.abs(a[:,1]-a[:,2])),medae_px=np.median(a[:,3]),medrel_percent=100*np.median(a[:,4]))
  print(ds,name,*(round(x,3) for x in list(r.values())[3:]))
  records.append(r)
 if save:np.savez_compressed(ds+'-trace.npz',**out)
 return records
if __name__=='__main__':
 rows=[r for name in sys.argv[2:] for r in score(name,sys.argv[1],True)]
 with open('depth_comparison.csv','w') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
