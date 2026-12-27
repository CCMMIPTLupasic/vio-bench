"""Offline combinations between time-aligned streams; timings not additive."""
from audit import *
from scipy.spatial.transform import Rotation
def compose(A,B,alpha=1.,fraction=.5,model='body'):
    np.testing.assert_array_equal(A[:,0],B[:,0])
    x=Rotation.from_quat(A[:,4:8])*Rotation.from_quat(B[:,4:8]).inv()
    align=x[:-1]*Rotation.from_rotvec(fraction*(x[:-1].inv()*x[1:]).as_rotvec())
    da=np.diff(A[:,1:4],axis=0);db=np.diff(B[:,1:4],axis=0)
    by_direction=da*(np.linalg.norm(db,axis=1)/np.maximum(1.e-10,np.linalg.norm(da,axis=1)))[:,None]
    transferred=align.apply(db) if model=='body' else by_direction
    out=A[:,:8].copy()
    out[1:,1:4]=A[0,1:4]+np.cumsum((1-alpha)*da+alpha*transferred,axis=0)
    return out
def run(file,external=False):
 rows,_,data,_=read(d/file,external)
 results=[]
 for ds in sorted({k[0] for k in data}):
  gt,arm=[data[ds,'ref',k] for k in ('gt','lever')]
  for a in ('singleNormalized','singleDensity','balanced','capture','singleScalar','singleShuffle0'):
   if (ds,a,'p') not in data:continue
   A=data[ds,a,'p']
   for b in ('gate85','raysoft','rayq','shared','singleNormalized','balanced'):
    if a==b:continue
    B=data.get((ds,b,'b'),data.get((ds,b,'p')))
    if B is None:continue
    for where,k in [('start',0.),('mid',.5),('end',1.),('length',.5)]:
     P=compose(A,B,fraction=k,model='length' if where=='length' else 'body')
     v=measure(P,gt,arm)
     results.append(dict(ds=ds,orientation=a,translation=b,anchor=where,ape_m=v['ape_m'],length_mm=1000*v['mean_2s']))
     if a=='singleNormalized' and (where=='end' or ds=='m3ed' and b=='gate85'):print(ds,b,where,round(v['ape_m'],4),round(v['mean_2s']*1000,3))
 write('mixed.csv',results)
if __name__=='__main__':run(sys.argv[1],'--all' in sys.argv)
