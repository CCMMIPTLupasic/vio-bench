import numpy as np,zipfile,io,sys,csv
from metric_offset import solve_pair,OnlineOffset
from bias_tracks import relative_rotation
from check_depth import read
maps={'m3ed':('depthTree.zip','lidarA'),'sand':('depthSand.zip','lidarB'),'ponds':('depthPonds.zip','lidarC')}
def assess(name):
 with zipfile.ZipFile('observed.zip') as z:
  a=np.load(io.BytesIO(z.read('probe'+name+'/'+name+'.npz')))
  K=a['K'];flow=a['flow'].astype(float)
 z=np.load('../night/'+('m3ed-imu' if name=='m3ed' else name)+'.npz')
 T,stamps,omega=[z[k] for k in ['T','stamps','rates']]
 meta,a,fb=read(*maps[name])
 x,y,d,g,support,spread,lx,ly,ok,k,dt=a
 stable=(support>=5)&(spread<1.10)
 ticks=np.unique(k[stable])
 truth=np.array([np.median((g-d)[stable&(k==i)]) for i in ticks])
 records=[]
 for q in np.split(flow,np.where(np.diff(flow[:,0])!=0)[0]+1):
  frame=int(q[0,0]);t=frame*.12
  R=relative_rotation(t,t+.12,stamps,omega,T)
  if R is None:continue
  rec=[frame]
  for opts in [{},{'correct_rotation':True},{'parallax':10.},{'noise':.6},{'noise':.15},{'parallax':3.}]:
   p=solve_pair(q[:,1:3],q[:,3:5],q[:,5],K,R,**opts)
   rec.append(p[0] if p else np.nan)
  records.append(rec)
 table=np.array(records)
 np.savetxt(name+'-joint.csv',table,delimiter=',')
 for col in range(1,table.shape[1]):
  q=OnlineOffset()
  hist=[]
  for frame,val in table[:,[0,col]]:
   hist.append(q.update(frame*.12,[(val,1.)]))
  b=np.array(hist)
  ref=np.interp(table[:,0],ticks,truth)
  sel=table[:,0]>42
  print(name,col,np.isfinite(table[:,col]).sum(),'estimate/target',round(np.median(b),2),round(np.median(ref),2),'med abs',round(np.median(abs(b[sel]-ref[sel])),3), 'trace',b[::90].round(2))
for n in sys.argv[1:]:assess(n)
