import numpy as np
def reference(packet,evaluation,count,*,details=False):
 prefix=f'w{count}_';q=packet[prefix+'query'];tracks=packet[prefix+'tracks'];visible=packet[prefix+'visible'];K=packet['K'];rc=evaluation[prefix+'Rwc'];pc=evaluation[prefix+'position'];cw=rc.transpose(0,2,1);Pall=np.concatenate([cw,-np.einsum('nij,nj->ni',cw,pc)[...,None]],axis=2);baseline=float(np.linalg.norm(np.ptp(pc,axis=0)));truth={}
 for pid in range(len(q)):
  s=int(q[pid,0]);select=np.flatnonzero(visible[:,pid]&(np.arange(len(tracks))>=s));xy=tracks[select,pid]
  if len(select)<4:continue
  norm=np.c_[(xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1],np.ones(len(xy))];P=Pall[select];A=np.stack([norm[:,0,None]*P[:,2]-P[:,0],norm[:,1,None]*P[:,2]-P[:,1]],axis=1).reshape(-1,4);_,_,v=np.linalg.svd(A,full_matrices=False)
  if abs(v[-1,3])<1e-12:continue
  world=v[-1,:3]/v[-1,3];cam=np.einsum('nij,nj->ni',cw[select],world-pc[select]);Z=cam[:,2];uv=cam[:,:2]/Z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];res=np.linalg.norm(uv-xy,axis=1);dirs=world-pc[select];dirs/=np.linalg.norm(dirs,axis=1)[:,None];parallax=np.degrees(np.arccos(np.clip((dirs@dirs.T).min(),-1,1)))
  if baseline>.1 and parallax>=1 and np.median(res)<=2 and np.quantile(res,.9)<=4 and (Z>.3).all() and (Z<100).all():
   z=float((cw[s]@(world-pc[s]))[2])
   if z>.3:truth[pid]=dict(source_Z=z,frames=select.tolist(),target_Z=Z.tolist()) if details else z
 return truth
