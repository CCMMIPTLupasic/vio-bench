"""Counterfactual orientation replacements on M3ED, with a fixed global initial alignment."""
from diagnosis import *
import itertools
def axes(p,gt,T):
 t=p[:,0]
 mask=(t>=gt[0,0])&(t<=gt[-1,0])
 t=t[mask]
 y=np.stack([np.interp(t,gt[:,0],gt[:,k]) for k in range(1,4)],axis=1)
 G=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t)
 R=Rotation.from_quat(p[mask,4:8])
 x=p[mask,1:4]
 D=np.diff(x,axis=0)
 Dbody=R[:-1].inv().apply(D)
 al=G[0]*R[0].inv()
 F=T[:3,:3]
 log=(al*R*G.inv()).as_rotvec()
 rows=[]
 for scope,basis in [('world',np.broadcast_to(G[0].as_matrix()@F,(len(t),3,3))),('camera',G.as_matrix()@F)]:
  err=np.einsum('nji,nj->ni',basis,log)
  for flags in itertools.product([0,1],repeat=3):
   changed=Rotation.from_rotvec(np.einsum('nij,nj->ni',basis,err*(1-np.array(flags))))*G
   z=integrate(changed[:-1].apply(Dbody))
   rows.append(dict(frame=scope,corrected=''.join(k for k,flag in zip('xyz',flags) if flag) or 'none',ape_m=rigid(z,y),**{'rms_deg_'+k:float(np.degrees(np.mean(err[:,j]**2)**.5)) for j,k in enumerate('xyz')}))
 return rows
if __name__=='__main__':
 _,_,data,_=read(d/sys.argv[1])
 a=np.load(d/'ref.npz')
 rows=[dict(row,mode=m) for m in ['balanced','capture','gate85','shared','raysoft'] for row in axes(data['m3ed',m,'p'],a['gt'],a['T'])]
 write('axis.csv',rows)
 for row in rows:
  if row['mode']=='gate85':print(*list(row.values())[:2],*[round(v,3) for v in list(row.values())[2:6]])
