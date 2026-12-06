"""Offline independent source-Z promotion: no BA translation, depth or GT input."""
import json,time
from pathlib import Path
import numpy as np
from sparse_pose_core import fixed_rotation
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'
def promote(packet,count):
 key=f'w{count}_';q,tracks,visible=[packet[key+k] for k in ('query','tracks','visible')]
 birth=q[:,0].astype(int);source=packet[key+'source_rho'];sp=packet[key+'source_precision'];tr=packet[key+'target_rho'];tp=packet[key+'target_precision'];rot=packet[key+'rotations'];query_valid=packet[key+'valid_query'];K=packet['K'];fb=float(packet['fb']);times=packet[key+'timestamps']
 source_ok=(source>0)&(sp>0)&query_valid;proposals={};pnp_pairs=0;good_pairs=0
 for s in np.unique(birth):
  group=np.flatnonzero((birth==s)&query_valid)
  for j in range(s+1,len(tracks)):
   born=group[source_ok[group]&visible[j,group]]
   if len(born)<8:continue
   relative=rot[j].T@rot[s];pnp_pairs+=1
   T,n=fixed_rotation(q[born,1:],tracks[j,born],source[born]*fb,K,fb,relative,bias=0.)
   if T is None or n<8:continue
   good_pairs+=1;translation=-relative@T[:3,3]
   ids=group[~source_ok[group]&visible[j,group]&(tr[j,group]>0)&(tp[j,group]>0)]
   if not len(ids):continue
   rays=np.c_[(q[ids,1]-K[0,2])/K[0,0],(q[ids,2]-K[1,2])/K[1,1],np.ones(len(ids))]
   az=(rays@relative.T)[:,2];denominator=1/tr[j,ids]-translation[2]
   with np.errstate(divide='ignore',invalid='ignore'):
    rho=az/denominator
    sigma0=np.abs(az/denominator**2)/(tr[j,ids]**2*np.sqrt(tp[j,ids]))
    sigma=np.sqrt(sigma0**2+(az*.03/denominator**2)**2+(np.linalg.norm(rays,axis=1)*np.deg2rad(.5)/denominator)**2)
    X=(rays/rho[:,None])@relative.T+translation
    uv=X[:,:2]/X[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
   good=np.isfinite(rho)&(rho>0)&np.isfinite(sigma)&(sigma/rho<.2)&(X[:,2]>0)&(np.linalg.norm(uv-tracks[j,ids],axis=1)<3.)
   for pid,value in zip(ids[good],rho[good]):proposals.setdefault(int(pid),[]).append((j,float(value)))
 accepted={}
 for pid,rows in proposals.items():
  frames=np.array([r[0] for r in rows]);values=np.array([r[1] for r in rows]);median=np.median(values);keep=np.abs(values-median)/median<=.1
  if keep.sum()>=3 and np.ptp(frames[keep])>=4:accepted[pid]=float(1/np.median(values[keep]))
 return dict(count=count,missing_birth=int((~source_ok&query_valid).sum()),pnp_pairs=pnp_pairs,good_pairs=good_pairs,candidate_points=len(proposals),accepted=accepted,available_at_s=float(times[-1]),max_camera_used_s=float(times[-1]),max_gyro_used_s=float(times[-1]))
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
def main():
 packet=np.load(D/'promotion-export/method-input.npz');evaluation=np.load(D/'promotion-export/evaluation-only.npz');counts=[171,201,301,501,751,901,971,1025];start=time.perf_counter();rows=[]
 for count in counts:
  row=promote(packet,count);truth=reference(packet,evaluation,count);ratios=[z/truth[pid] for pid,z in row['accepted'].items() if pid in truth]
  row.update(scored_points=len(ratios),median_ratio=float(np.median(ratios)) if ratios else None,median_abs_relative_error=float(np.median(np.abs(np.array(ratios)-1))) if ratios else None);rows.append(row)
 for i in (2,4):
  allowed={f'w{n}_' for n in counts[:i+1]};prefix={k:packet[k] for k in packet.files if k in ('K','fb') or any(k.startswith(x) for x in allowed)}
  assert promote(prefix,counts[i])['accepted']==rows[i]['accepted']
 result=dict(windows=rows,CPU_analysis_s=time.perf_counter()-start,scope='Offline causal-input source-depth promotion proxy; GT only in separate evaluation; not a new VO trajectory or APE',method='Stereo-born sourcepoints+frozenpastgyro R fit metricT; no current BA translation/depth; promote missing sourceZ from>=3targetdepths spanning>=4frames',limitations='Recorded M3ED+1.5px retained; source stereo reliability limitsPnP; uncertainty floors heuristic, not calibrated; CT3 entire window only available at its end')
 (D/'promotion-proxy.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
