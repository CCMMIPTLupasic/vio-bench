"""Constrained visual/depth BA with a continuous past-only gyro heading.

This is a fixed-calibration model, not a probabilistic yaw observation and not
an estimated-bias filter. One heading equality per free pose replaces one
visual rotation degree of freedom. Position, tilt and inverse depth still
share the original reprojection objective. No output reorientation is applied.
The reference axis is nominal initial-camera -Y, never claimed as gravity.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.transform import Rotation
from imu_rotation import load_sidecar
from imu_factor_reference import camera_left_to_body_right_jacobian


def skew(v):
 x,y,z=v
 return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def heading_residual(R,Rgyro,forward,axis):
 """Angle current-minus-gyro and derivative for right body SO(3) increments."""
 f=np.asarray(R)@forward;target=np.asarray(Rgyro)@forward
 v=f-axis*(axis@f);w=target-axis*(axis@target)
 if min(np.linalg.norm(v),np.linalg.norm(w))<.5:
  raise ValueError('Degenerate nominal-axis forward projection')
 error=np.arctan2(axis@np.cross(w,v),w@v)
 derivative=np.cross(axis,v)@(-R@skew(forward))/(v@v)
 return float(error),derivative


class HeadingConstraintBA:
 def __init__(self,path,times,out):
  import gtsam as g
  self.g=g;self.mode='fixed';self.config,imu,_=load_sidecar(path);c=self.config
  self.Tbc=np.asarray(c['T_imu_cam'],float);self.Tcb=np.linalg.inv(self.Tbc);self.bridge=camera_left_to_body_right_jacobian(self.Tcb)
  self.forward=self.Tbc[:3,2];self.up_body=np.asarray(c.get('heading_axis_imu',-self.Tbc[:3,1]),float)
  if self.up_body.shape!=(3,) or not np.isfinite(self.up_body).all() or np.linalg.norm(self.up_body)<1e-8:raise ValueError('Finite nonzero body heading axis required')
  self.up_body/=np.linalg.norm(self.up_body);self.bias=np.asarray(c['gyro_bias_rad_s'],float)
  self.update_subspace=c.get('gyro_update_subspace','full')
  if self.update_subspace not in ('full','yaw_translation'):raise ValueError('gyro_update_subspace must be full or yaw_translation')
  self.available=float(c.get('bias_available_after_s',float(times[0])+4.))
  self.t=imu[:,0]*1e-9+float(c['time_offset_s']);self.w=imu[:,1:4];self.maxgap=float(c['max_gap_s'])
  if np.any(np.diff(self.t)<=0):raise ValueError('Increasing IMU timestamps required')
  self.axis=None;self.anchor_time=None;self.gyro_rotation=None;self.integrated_to=None;self.targets={};self.latest=-np.inf;self.steps=0
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
  self.summary=dict(backend='Original visual/depth Schur with exact gyro-heading equality',bias_estimated=False,accelerometer_used=False,gravity_used=False,axis_source='First initialized rectified camera -Y; nominal, physical vertical unverified',hard_heading_constraint=True,output_reorientation=False,full_marginalization=False,noise_model='Deterministic fixed-bias equality; no covariance or posterior claim',max_gyro_time_used_s=None)
  if 'heading_axis_source' in c:self.summary['axis_source']=c['heading_axis_source']

 def observe(self,t,Twc):
  """Commit once after each image update; use only this already computed pose."""
  t=float(t);Twb=np.asarray(Twc,float)@self.Tcb
  if self.axis is None:
   self.axis=Rotation.from_matrix(Twb[:3,:3]).as_matrix()@self.up_body;self.axis/=np.linalg.norm(self.axis)
  if self.anchor_time is None and t>=self.available:
   self.anchor_time=t;self.gyro_rotation=Rotation.from_matrix(Twb[:3,:3]).as_matrix();self.integrated_to=t;self.targets[t]=self.gyro_rotation.copy()

 def active(self,t):return self.anchor_time is not None and float(t)>self.anchor_time

 def target(self,t):
  t=float(t)
  if t in self.targets:return self.targets[t]
  if self.integrated_to is None or t<self.integrated_to:raise ValueError('Missing past gyro target')
  a=self.integrated_to;lo=np.searchsorted(self.t,a,side='right')-1;hi=np.searchsorted(self.t,t,side='left')
  if lo<0:raise ValueError('Gyro missing at anchor')
  knots=np.r_[a,self.t[lo+1:hi],t];ids=np.searchsorted(self.t,knots[:-1],side='right')-1
  if np.any(knots[1:]-self.t[ids]>self.maxgap*(1+1e-9)):raise ValueError('Gyro gap or unavailable endpoint')
  R=self.gyro_rotation
  for dt,i in zip(np.diff(knots),ids):R=R@Rotation.from_rotvec((self.w[i]-self.bias)*dt).as_matrix()
  self.latest=float(self.t[ids[-1]]);self.integrated_to=t;self.gyro_rotation=R;self.targets[t]=R.copy()
  if self.latest>t:raise AssertionError('Future gyro used')
  return R

 def solve(self,Tcw,times,fixedp,S,y,*,ep=100.,lm=1e-4):
  started=time.perf_counter();g=self.g;Tcw=np.asarray(Tcw,float);times=np.asarray(times,float);S=np.asarray(S,float);y=np.asarray(y,float);n=len(Tcw)-fixedp;nx=6*n
  if not self.active(times[-1]):raise ValueError('Heading constraint not initialized')
  if S.shape!=(nx,nx) or y.shape!=(nx,) or not np.isfinite(S).all() or not np.isfinite(y).all():raise ValueError('Finite visual Schur matrix and rhs required')
  # Targets extend chronologically exactly once, regardless of BA repetitions.
  for t in times:
   if t>=self.anchor_time:self.target(t)
  A=[];errors=[];indices=[]
  for i in range(fixedp,len(Tcw)):
   if times[i]<self.anchor_time:continue
   R=(np.linalg.inv(Tcw[i])@self.Tcb)[:3,:3];e,J=heading_residual(R,self.targets[float(times[i])],self.forward,self.axis);row=np.zeros(nx);row[6*(i-fixedp):6*(i-fixedp+1)]=np.r_[J,np.zeros(3)]@self.bridge;A.append(row);errors.append(e);indices.append(i)
  A=np.asarray(A);errors=np.asarray(errors);H=.5*(S+S.T)+np.diag(ep+lm*np.maximum(np.diag(S),0.));factor=cho_factor(H,lower=True);dx=cho_solve(factor,y)
  visual_dx=dx.copy()
  if len(A):
   if self.update_subspace=='yaw_translation':
    basis=np.zeros((nx,4*n))
    for k in range(n):
     basis[6*k:6*k+3,4*k:4*k+3]=np.eye(3)
     basis[6*k+3:6*k+6,4*k+3]=-Tcw[fixedp+k,:3,:3]@self.axis
    sub=basis.T@H@basis;constraints=A@basis;C=cho_solve(cho_factor(.5*(sub+sub.T),lower=True),constraints.T);M=constraints@C;lagrange=cho_solve(cho_factor(.5*(M+M.T),lower=True),A@dx+errors);dx-=basis@C@lagrange
   else:
    C=cho_solve(factor,A.T);M=A@C;lagrange=cho_solve(cho_factor(.5*(M+M.T),lower=True),A@dx+errors);dx-=C@lagrange
  linear_error=float(np.max(np.abs(A@dx+errors))) if len(A) else 0.
  # Project the nonlinear retraction onto the same heading manifold. Keep body
  # position fixed in this correction; metric camera/IMU lever is not scaled.
  steps=dx.reshape(n,6).copy();post=[]
  for i in indices:
   k=i-fixedp;camera=g.Pose3.Expmap(np.r_[steps[k,3:],steps[k,:3]]).matrix()@Tcw[i];body=np.linalg.inv(camera)@self.Tcb
   reference=body[:3,:3]
   if self.update_subspace=='yaw_translation':
    v=visual_dx.reshape(n,6)[k];visual_camera=g.Pose3.Expmap(np.r_[v[3:],v[:3]]).matrix()@Tcw[i];reference=(np.linalg.inv(visual_camera)@self.Tcb)[:3,:3]
   e,_=heading_residual(reference,self.targets[float(times[i])],self.forward,self.axis);body[:3,:3]=Rotation.from_rotvec(-e*self.axis).as_matrix()@reference;camera=np.linalg.inv(body@self.Tbc);delta=g.Pose3.Logmap(g.Pose3(camera@np.linalg.inv(Tcw[i])));steps[k]=np.r_[delta[3:],delta[:3]];post.append(heading_residual(body[:3,:3],self.targets[float(times[i])],self.forward,self.axis)[0])
  if not np.isfinite(steps).all():raise FloatingPointError('Nonfinite constrained BA step')
  self.steps+=1;self.summary.update(gyro_update_subspace=self.update_subspace,steps=self.steps,time_s=float(times[-1]),anchor_time_s=self.anchor_time,max_gyro_time_used_s=self.latest,constraints=len(A),linear_constraint_error_rad=linear_error,nonlinear_constraint_error_rad=float(np.max(np.abs(post))) if post else 0.,initial_heading_error_max_rad=float(np.max(np.abs(errors))) if len(errors) else 0.,CPU_step_s=time.perf_counter()-started,bias_rad_s=self.bias.tolist())
  with (self.out/'heading_constraint_iterations.jsonl').open('a') as f:f.write(json.dumps(self.summary)+'\n')
  return steps

 def save(self):
  (self.out/'heading_constraint_summary.json').write_text(json.dumps(dict(summary=self.summary,config=self.config),indent=2))
