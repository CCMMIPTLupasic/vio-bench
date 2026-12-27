"""Raw anchored-bearing/depth + IMU graph with true GTSAM fixed-lag marginalization.

No VO pose pseudo-factors. Source image bearings remain fixed so cached queries
stay identical. Source poses live until their last anchored observation ages out.
"""
from pathlib import Path
import json,time,os
import numpy as np
from scipy.spatial.transform import Rotation
from imu_rotation import load_sidecar
from imu_preintegration import IMUNoise,IMUStream,factor_linearization,hat
from imu_factor_reference import BodyState

# Engineering guard for a partially relinearized incremental solve. This is
# a relative objective tolerance, not an IMU/depth uncertainty or factor weight.
# Use GTSAM's nominal nonlinear convergence scale (1e-5), while still rejecting
# nonfinite states and larger increases. Record every positive change explicitly.
STEP_RELATIVE_TOLERANCE=1e-5


def trial_exp(ell):
 """C1 continuation outside the accepted state's numerical domain.

 LM evaluates rejected trial points before it can increase damping. Ordinary
 exp overflows there. Values inside [-50,50] remain exactly exponential;
 check_estimate still rejects accepted states outside that domain.
 """
 ell=float(ell)
 if ell>50:return np.exp(50.)*(1+ell-50),np.exp(50.)
 if ell<-50:
  d=1-50-ell
  return np.exp(-50.)/d,np.exp(-50.)/d**2
 r=np.exp(ell);return r,r


def anchored_geometry(Twi,Twj,Tbc,ray,ell):
 rho,drho=trial_exp(ell);Xi=ray/rho;Xbi=Tbc[:3,:3]@Xi+Tbc[:3,3]
 Pw=Twi[:3,:3]@Xbi+Twi[:3,3];Xbj=Twj[:3,:3].T@(Pw-Twj[:3,3]);Rcb=Tbc[:3,:3].T
 Xj=Rcb@(Xbj-Tbc[:3,3]);A=Rcb@Twj[:3,:3].T@Twi[:3,:3]
 Ji=A@np.c_[-hat(Xbi),np.eye(3)];Jj=Rcb@np.c_[hat(Xbj),-np.eye(3)]
 Js=(-A@Tbc[:3,:3]@Xi*drho/rho)[:,None]
 return Xj,Ji,Jj,Js


def projected_residual(Twi,Twj,Tbc,ray,ell,K,xy,rho_obs=None):
 X,A,B,C=anchored_geometry(Twi,Twj,Tbc,ray,ell);x,y,z=X
 if not np.isfinite(X).all():raise FloatingPointError('Nonfinite anchored projection')
 # Constant-denominator extension for rejected trials behind camera. Its
 # derivative must match the extension, rather than the unclamped quotient.
 dz=1. if z>1e-4 else 0.;z=max(z,1e-4)
 if rho_obs is None:
  fx,fy,cx,cy=K;r=np.array([fx*x/z+cx,fy*y/z+cy])-xy
  J=np.array([[fx/z,0,-dz*fx*x/z**2],[0,fy/z,-dz*fy*y/z**2]])
 else:r=np.array([1/z-rho_obs]);J=np.array([[0,0,-dz/z**2]])
 return r,J@A,J@B,J@C


def metric_anchor_seed(source_rho,source_precision,T_source_target,K_target,xy,target_rho,target_precision):
 """Initialize an anchored depth from one of its actual metric measurements.

 Target depth is Z in the target camera: back-project there, transform the
 point into the source camera, then take source inverse Z. No extra factor
 is introduced and the source bearing remains fixed.
 """
 if np.isfinite([source_rho,source_precision]).all() and source_rho>0 and source_precision>0:
  return float(source_rho),'source'
 if not np.isfinite([target_rho,target_precision]).all() or target_rho<=0 or target_precision<=0:return None,None
 fx,fy,cx,cy=K_target;u,v=xy
 X=np.array([(u-cx)/fx,(v-cy)/fy,1.])/target_rho
 X=T_source_target[:3,:3]@X+T_source_target[:3,3]
 if not np.isfinite(X).all() or X[2]<=1e-4:return None,None
 return float(1/X[2]),'target'


class GraphVIO:
 def __init__(self,path,times,out):
  import gtsam
  self.g=gtsam;self.config,self.imu,self.gyro=load_sidecar(path);c=self.config
  self.times=np.asarray(times,float);self.origin=self.times[0];self.out=Path(out);self.Tbc=np.asarray(c['T_imu_cam'],float);self.Tcb=np.linalg.inv(self.Tbc)
  self.stream=self.make_stream()
  self.lag=float(c.get('lag_s',max(2.,18*np.median(np.diff(self.times)))))
  self.smoother=self.make_smoother()
  self.estimate=gtsam.Values();self.frame=-1;self.created=0;self.seen=set();self.measurements={};self.points={};self.archive={};self.last_added_bias=None;self.failed=False
  self.summary=dict(updates=0,visual_factors=0,depth_factors=0,imu_factors=0,imu_unavailable=0,active_keys=0,marginalized_keys=0,lag_s=self.lag,visual_pose_measurements=False,gravity_estimated=True,bias_estimated=True,source_bearings_fixed=True,raw_factor_deduplication=True,backend='GTSAM4.3 IncrementalFixedLagSmoother QR',factor_lifetime='Accepted pixel/depth factor once per point/frame; robust loss, no repeated remeasurement')
  self.summary.update(optimizer='Dogleg SEARCH_EACH_ITERATION, delta1, wildfire0',source_seeds=0,target_seeds=0,invalid_seed_skipped=0,checked_steps=0,export_depth_clipping=False)
  self.summary.update(objective_relative_tolerance=STEP_RELATIVE_TOLERANCE,small_increase_steps=0,max_relative_increase=0.)

 def make_stream(self):
  c=self.config
  return IMUStream(self.imu[:,0]/1e9,self.imu[:,1:4],self.imu[:,4:7],IMUNoise(**c['noise']),max_gap_s=c['max_gap_s'],time_offset_s=c['time_offset_s'])

 def make_smoother(self):
  g=self.g;params=g.ISAM2Params();params.relinearizeSkip=1;params.setRelinearizeThreshold(.05);params.setFactorization('QR');params.findUnusedFactorSlots=True
  dogleg=g.ISAM2DoglegParams();dogleg.setInitialDelta(1.);dogleg.setAdaptationMode('SEARCH_EACH_ITERATION');dogleg.setWildfireThreshold(0.)
  params.setOptimizationParams(dogleg);params.evaluateNonlinearError=True
  return g.IncrementalFixedLagSmoother(self.lag,params)

 def refine_estimate(self):return self.checked_update()

 def key(self,kind,i):return self.g.symbol(kind,int(i))

 def state_value(self,values,key):
  kind=self.g.Symbol(key).chr()
  if kind==ord('x'):return values.atPose3(key)
  if kind==ord('l'):return values.atPoint3(key)
  return values.atVector(key)

 def check_estimate(self,values):
  """Validate internal states, including depths that used to be clipped only on export."""
  lo=hi=None
  for key in values.keys():
   kind=self.g.Symbol(key).chr()
   if kind==ord('x'):
    if not np.isfinite(values.atPose3(key).matrix()).all():raise FloatingPointError('Nonfinite VIO pose')
   else:
    v=self.state_value(values,key)
    if not np.isfinite(v).all():raise FloatingPointError('Nonfinite VIO vector/depth')
    if kind==ord('d'):
     ell=float(v[0])
     if abs(ell)>50:raise FloatingPointError('Internal log inverse depth outside numerical safety range')
     lo=ell if lo is None else min(lo,ell);hi=ell if hi is None else max(hi,ell)
  return [lo,hi]

 def checked_update(self,*args):
  self.smoother.update(*args)
  result=self.smoother.getISAM2Result();before=float(result.getErrorBefore());after=float(result.getErrorAfter())
  if not np.isfinite([before,after]).all() or after>before+STEP_RELATIVE_TOLERANCE*max(1.,abs(before)):
   raise FloatingPointError(f'Unsafe nonlinear VIO step: objective {before} -> {after}')
  values=self.smoother.calculateEstimate();limits=self.check_estimate(values)
  self.summary.update(checked_steps=self.summary['checked_steps']+1,step_cost_before=before,step_cost_after=after,logrho_range=limits)
  change=(after-before)/max(1.,abs(before))
  self.summary.update(small_increase_steps=self.summary['small_increase_steps']+int(change>0),max_relative_increase=max(self.summary['max_relative_increase'],change))
  return values

 def imu_factor(self,i,j,m):
  g=self.g;keys=[self.key('x',i),self.key('v',i),self.key('b',i),self.key('x',j),self.key('v',j),self.key('b',j),self.key('g',0)]
  def error(f,values,H):
   def state(k):
    T=values.atPose3(self.key('x',k));return BodyState(T.rotation().matrix(),T.translation(),values.atVector(self.key('v',k)),values.atVector(self.key('b',k)))
   r,A,B,C=factor_linearization(state(i),state(j),values.atVector(self.key('g',0)),m)
   if H is not None:
    for n,J in enumerate([A[:,:6],A[:,6:9],A[:,9:],B[:,:6],B[:,6:9],B[:,9:],C]):H[n]=np.asfortranarray(J)
   return r
  return g.CustomFactor(g.noiseModel.Unit.Create(15),keys,error)

 def observation(self,i,j,pid,ray,K,xy,weights,rho_obs=None,precision=None):
  g=self.g;keys=[self.key('x',i),self.key('x',j),self.key('d',pid)]
  sigma=(np.array([1/np.sqrt(precision)]) if rho_obs is not None else 1/np.sqrt(np.maximum(weights,1e-6)))
  noise=g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(3.),g.noiseModel.Diagonal.Sigmas(sigma))
  def error(f,values,H):
   r,A,B,C=projected_residual(values.atPose3(keys[0]).matrix(),values.atPose3(keys[1]).matrix(),self.Tbc,ray,values.atVector(keys[2])[0],K,xy,rho_obs)
   if H is not None:
    H[0]=np.asfortranarray(A);H[1]=np.asfortranarray(B);H[2]=np.asfortranarray(C)
   return r
  return g.CustomFactor(noise,keys,error)

 def birth_factor(self,pid,rho,precision):
  g=self.g;key=self.key('d',pid)
  def error(f,v,H):
   r,dr=trial_exp(v.atVector(key)[0])
   if H is not None:H[0]=np.array([[dr]],order='F')
   return np.array([r-rho])
  return g.CustomFactor(g.noiseModel.Isotropic.Sigma(1,1/np.sqrt(precision)),[key],error)

 def seed_pose(self,k,Twb,new):
  if k in self.archive:return self.g.Pose3(self.archive[k])
  if k>0:
   previous=self.key('x',k-1)
   source=new if new.exists(previous) else self.estimate
   if source.exists(previous):
    relative=np.linalg.solve(Twb[k-1],Twb[k])
    return source.atPose3(previous).compose(self.g.Pose3(relative))
  return self.g.Pose3(Twb[k])

 def add_states(self,n,Twb,new,factors,stamps,active,now):
  g=self.g
  G=self.key('g',0)
  def seed_state(k):
   return self.seed_pose(k,Twb,new)
  for k in range(self.created,n):
   x,v,b=[self.key(c,k) for c in ['x','v','b']];new.insert(x,seed_state(k));new.insert(v,np.zeros(3));new.insert(b,np.r_[self.config['accel_bias_m_s2'],self.config['gyro_bias_rad_s']]);tk=float(self.times[k]-self.origin)
   for key in [x,v,b]:stamps[key]=tk;active.add(key)
   if k==0:
    factors.add(g.PriorFactorPose3(x,seed_state(0),g.noiseModel.Isotropic.Sigma(6,1e-5)))
    force=np.asarray(self.config['initial_specific_force']);gravity=-Twb[0][:3,:3]@force;gravity*=9.80665/np.linalg.norm(gravity)
    new.insert(G,gravity);stamps[G]=now;active.add(G)
    factors.add(g.PriorFactorVector(G,gravity,g.noiseModel.Isotropic.Sigma(3,.5)))
    def gravity_norm(f,values,H):
     vector=values.atVector(G);norm=np.linalg.norm(vector)
     if H is not None:H[0]=np.asfortranarray((vector/max(norm,1e-9))[None])
     return np.array([norm-9.80665])
    factors.add(g.CustomFactor(g.noiseModel.Isotropic.Sigma(1,.05),[G],gravity_norm))
   available=False
   if k>0:
    try:m=self.stream.integrate(self.times[k-1],self.times[k],np.r_[self.config['accel_bias_m_s2'],self.config['gyro_bias_rad_s']]);available=True
    except ValueError:self.summary['imu_unavailable']+=1
   if available:
    factors.add(self.imu_factor(k-1,k,m));self.summary['imu_factors']+=1
   if k==0 or not available:
    factors.add(g.PriorFactorVector(b,np.r_[self.config['accel_bias_m_s2'],self.config['gyro_bias_rad_s']],g.noiseModel.Diagonal.Sigmas(np.r_[np.full(3,.3),np.full(3,.01)])))
    factors.add(g.PriorFactorVector(v,np.zeros(3),g.noiseModel.Isotropic.Sigma(3,10.)))
  self.created=n;stamps[G]=now

 def ingest(self,Tcw,patch,K,xy,weight,src,dst,point,slam):
  if self.failed:raise RuntimeError('VIO graph is failed; reinitialize instead of reusing a rejected state')
  g=self.g;n=len(Tcw);now=float(self.times[n-1]-self.origin);new=g.Values();factors=g.NonlinearFactorGraph();stamps={};active=set(self.estimate.keys());Twb=[np.linalg.inv(T)@self.Tcb for T in Tcw]
  self.add_states(n,Twb,new,factors,stamps,active,now)
  birthrho=slam.dprior_.detach().cpu().numpy();birthw=slam.dprior_w_.detach().cpu().numpy()
  # Same current-coordinate registered maps; source prior used exactly once.
  measured,precision,available_depth=slam.tracked_depth.sample(dst,xy)
  # Optional exact CPU replay inputs; inert when the environment variable is absent.
  capture=os.environ.get('VIO_GRAPH_CAPTURE_DIR')
  if capture:
   folder=Path(capture);folder.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(folder/f'{self.summary["updates"]:04d}-{n:04d}.npz',
    Tcw=Tcw,patch=patch,K=K,xy=xy,weight=weight,src=src,dst=dst,point=point,
    birthrho=birthrho,birthw=birthw,measured=measured,precision=precision,
    available_depth=available_depth,times=self.times)
  for k in range(len(point)):
   i,j,pid=int(src[k]),int(dst[k]),int(point[k]);obs=(pid,j)
   if i==j or obs in self.seen or not np.isfinite(weight[k]).all() or not (weight[k]>0).all():continue
   xi,xj,dk=self.key('x',i),self.key('x',j),self.key('d',pid)
   if xi not in active or xj not in active:continue
   if pid not in self.points:
    if birthw[pid]<=0 and not available_depth[k]:continue
    u,v,_=patch[pid];fx,fy,cx,cy=K[i];ray=np.array([(u-cx)/fx,(v-cy)/fy,1.])
    Ti=(new if new.exists(xi) else self.estimate).atPose3(xi).matrix()@self.Tbc
    Tj=(new if new.exists(xj) else self.estimate).atPose3(xj).matrix()@self.Tbc
    rho,origin=metric_anchor_seed(birthrho[pid],birthw[pid],np.linalg.inv(Ti)@Tj,K[j],xy[k],measured[k],precision[k] if available_depth[k] else 0.)
    if rho is None:self.summary['invalid_seed_skipped']+=1;continue
    self.summary[origin+'_seeds']+=1
    new.insert(dk,np.array([np.log(rho)]));active.add(dk);self.points[pid]=(i,ray)
    if birthw[pid]>0 and birthrho[pid]>0:
     factors.add(self.birth_factor(pid,float(birthrho[pid]),float(birthw[pid])));self.summary['depth_factors']+=1
   if dk not in active:continue
   _,ray=self.points[pid]
   factors.add(self.observation(i,j,pid,ray,K[j],xy[k],weight[k]));self.summary['visual_factors']+=1
   if available_depth[k]:
    factors.add(self.observation(i,j,pid,ray,K[j],xy[k],weight[k],float(measured[k]),min(float(precision[k]),1e6)));self.summary['depth_factors']+=1
   stamps[dk]=now;stamps[xi]=now;self.seen.add(obs);self.measurements[obs]=np.asarray(xy[k]).copy()
  before=len(active)
  try:
   self.estimate=self.checked_update(factors,new,stamps);estimate=self.refine_estimate()
  except Exception:
   self.failed=True
   raise
  self.estimate=estimate
  self.measurements={obs:xy for obs,xy in self.measurements.items() if estimate.exists(self.key('d',obs[0])) and estimate.exists(self.key('x',obs[1]))}
  self.summary.update(updates=self.summary['updates']+1,active_keys=len(self.estimate.keys()),marginalized_keys=self.summary['marginalized_keys']+before-len(self.estimate.keys()),time_s=now)
  self.pose_updates={}
  for key in self.estimate.keys():
   symbol=g.Symbol(key)
   if symbol.chr()==ord('x'):
    k=symbol.index();T=self.estimate.atPose3(key).matrix();self.archive[k]=T;self.pose_updates[k]=T
  self.summarize_states(n)
  with (self.out/'graph_imu_iterations.jsonl').open('a') as f:f.write(json.dumps(self.summary)+'\n')

 def summarize_states(self,n):
  latest_v=self.estimate.atVector(self.key('v',n-1));latest_b=self.estimate.atVector(self.key('b',n-1));grav=self.estimate.atVector(self.key('g',0))
  if not np.isfinite(np.r_[latest_v,latest_b,grav]).all():raise FloatingPointError('Nonfinite VIO state')
  if np.linalg.norm(latest_v)>100 or np.linalg.norm(latest_b[:3])>10 or np.linalg.norm(latest_b[3:])>1:raise RuntimeError('Unphysical VIO state; preserve failure without automatic parameter search')
  self.summary.update(latest_velocity=latest_v.tolist(),latest_bias=latest_b.tolist(),gravity=grav.tolist())

 def predicted_cameras(self,Tcw):
  """Read-only VI states / causal IMU extrapolation for image-search hints.

  Never use a future visual pose as an IMU prediction. Without an accepted
  previous VI state or covered interval, no hint is emitted.
  """
  from track_image_refine import propagate_body
  from imu_factor_reference import BodyState
  cameras=np.asarray(Tcw,float).copy();valid=np.zeros(len(cameras),bool);states={}
  G=self.key('g',0)
  if self.failed or not self.estimate.exists(G):return cameras,valid
  gravity=self.estimate.atVector(G)
  for k in range(len(cameras)):
   x,v,b=[self.key(c,k) for c in ['x','v','b']]
   if all(self.estimate.exists(q) for q in (x,v,b)):
    pose=self.estimate.atPose3(x);states[k]=BodyState(pose.rotation().matrix(),pose.translation(),self.estimate.atVector(v),self.estimate.atVector(b))
   elif k>=self.created and k-1 in states:
    first=states[k-1]
    try:m=self.stream.integrate(self.times[k-1],self.times[k],first.bias)
    except ValueError:continue
    states[k]=propagate_body(first,gravity,m)
   if k in states:
    state=states[k];T=np.eye(4);T[:3,:3]=state.R;T[:3,3]=state.p
    cameras[k]=np.linalg.inv(T@self.Tbc);valid[k]=True
  return cameras,valid

 def update(self,poses,patches,intrinsics,targets,weights,ii,jj,kk,slam):
  import torch
  from joint_imu import camera_matrices_from_pose_data
  cpu=lambda x:x.detach().cpu().double().numpy()
  total=int(max(ii.max().item(),jj.max().item()))+1
  if total-1>self.frame:
   Tcw,_=camera_matrices_from_pose_data(cpu(poses.data[0,:total]));mid=patches.shape[-1]//2
   self.ingest(Tcw,cpu(patches[0,:,:,mid,mid]),cpu(intrinsics[0]),cpu(targets[0]),cpu(weights[0]),cpu(ii).astype(int),cpu(jj).astype(int),cpu(kk).astype(int),slam)
   self.frame=total-1
  data=poses.data.clone();updated=patches.clone();mid=patches.shape[-1]//2
  ids=list(self.pose_updates)
  if ids:
   matrices=np.array([np.linalg.inv(self.pose_updates[k]@self.Tbc) for k in ids])
   values=np.column_stack([matrices[:,:3,3],Rotation.from_matrix(matrices[:,:3,:3]).as_quat()])
   data[0,ids]=torch.as_tensor(values,device=data.device,dtype=data.dtype)
  ids=[];rhos=[]
  for pid in np.unique(cpu(kk).astype(int)):
   key=self.key('d',pid)
   if self.estimate.exists(key):ids.append(pid);rhos.append(np.exp(self.estimate.atVector(key)[0]))
  if ids:updated[0,ids,2,:,:]=torch.as_tensor(rhos,device=updated.device,dtype=updated.dtype)[:,None,None]
  return type(poses)(data),updated

 def save(self):
  (self.out/'graph_imu_summary.json').write_text(json.dumps(dict(summary=self.summary,config=self.config),indent=2))
