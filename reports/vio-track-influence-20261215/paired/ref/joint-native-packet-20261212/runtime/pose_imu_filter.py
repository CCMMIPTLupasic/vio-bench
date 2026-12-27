"""Opt-in, CPU-only pose/IMU error-state filter over archived metric visual poses.

Right SO(3) error; state order p,v,theta,ba,bg,g (18).
Visual poses are correlated pseudo-measurements with nominal covariance, not raw
independent feature constraints. No GT input, global alignment, or scale fit.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.spatial.transform import Rotation


def hat(x):
 a,b,c=x;return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])

def jr(x):
 t=np.linalg.norm(x);H=hat(x)
 return np.eye(3)-.5*H+H@H/6 if t<1e-5 else np.eye(3)-(1-np.cos(t))/t**2*H+(t-np.sin(t))/t**3*(H@H)

def jl_inv(x):
 t=np.linalg.norm(x);H=hat(x);a=1/12+t*t/720 if t<1e-4 else (1-.5*t/np.tan(.5*t))/t**2
 return np.eye(3)-.5*H+a*H@H

@dataclass(frozen=True)
class FilterConfig:
 position_sigma_m:float=.05
 rotation_sigma_rad:float=np.pi/180
 update_period_s:float=.2
 nis_limit:float=22.457744484825323 # chi2.ppf(.999,6), nominal diagnostic gate
 max_pose_separation_m:float=.5
 max_rotation_separation_rad:float=np.pi/12
 max_prediction_s:float=1.
 max_accel_bias_m_s2:float=1.
 max_gyro_bias_rad_s:float=.1
 max_gravity_seed_angle_rad:float=np.pi/6
 max_prefix_condition:float=1e5
 initial_velocity_sigma_m_s:float=.2
 initial_rotation_sigma_rad:float=np.pi/36
 initial_accel_bias_sigma:float=.5
 initial_gyro_bias_sigma:float=.05
 initial_gravity_sigma:float=.5


def should_correct(age,position_separation,rotation_separation,config,visual_reanchored=False):
 """Zero period consumes every available frame; reanchor already consumed it."""
 if visual_reanchored:return False
 return age>=config.update_period_s-1e-6 or position_separation>config.max_pose_separation_m or rotation_separation>config.max_rotation_separation_rad


def choose_initialization(fixed,candidate,config=FilterConfig()):
 """Bounds fixed before evaluation; bad fit never selected based on GT."""
 reasons=[];g0=np.array(fixed['gravity']);g=np.array(candidate['gravity']);ba=np.array(candidate['ba']);bg=np.array(candidate['bg'])
 if not candidate.get('optimizer_success',False):reasons.append('optimizer')
 if not np.isfinite(np.r_[g,ba,bg,candidate['v10']]).all():reasons.append('nonfinite')
 if np.linalg.norm(ba)>config.max_accel_bias_m_s2:reasons.append('accel_bias_bound')
 if np.linalg.norm(bg)>config.max_gyro_bias_rad_s:reasons.append('gyro_bias_bound')
 cosine=np.clip(g@g0/max(np.linalg.norm(g)*np.linalg.norm(g0),1e-20),-1,1)
 if np.arccos(cosine)>config.max_gravity_seed_angle_rad:reasons.append('gravity_direction')
 if candidate.get('prefix_position_rmse_m',float('inf'))>.1:reasons.append('prefix_fit_residual')
 if candidate.get('design_condition',float('inf'))>config.max_prefix_condition:reasons.append('weak_excitation')
 return (fixed if reasons else candidate),reasons

class PredictionExpired(RuntimeError):pass

class PoseIMUFilter:
 def __init__(self,R,p,v,g,ba,bg,noise,config=FilterConfig()):
  self.cfg=config;self.noise=dict(noise);self.R=np.array(R,float);self.p=np.array(p,float);self.v=np.array(v,float);self.g=np.array(g,float);self.g*=9.80665/np.linalg.norm(self.g);self.ba=np.array(ba,float);self.bg=np.array(bg,float)
  self.seed_g=self.g.copy();self.seed_ba=self.ba.copy();self.seed_bg=self.bg.copy();self.age=0.;self.P=self.initial_covariance();self.stats=dict(predict_steps=0,updates=0,resets=0,nis_resets=0,bound_resets=0,gap_resets=0,max_nis=0.);self.last={}
 def initial_covariance(self):
  c=self.cfg;s=np.r_[np.full(3,c.position_sigma_m),np.full(3,c.initial_velocity_sigma_m_s),np.full(3,c.initial_rotation_sigma_rad),np.full(3,c.initial_accel_bias_sigma),np.full(3,c.initial_gyro_bias_sigma),np.full(3,c.initial_gravity_sigma)]
  P=np.diag(s*s);u=self.g/np.linalg.norm(self.g);J=np.eye(18);J[15:18,15:18]=np.eye(3)-np.outer(u,u);return J@P@J.T
 def transition(self,dt,w,f):
  c=self.cfg;omega=np.asarray(w)-self.bg;force=np.asarray(f)-self.ba;phi=omega*dt;D=Rotation.from_rotvec(phi).as_matrix();J=jr(phi);R=self.R;A=np.eye(18)
  A[:3,3:6]=np.eye(3)*dt;A[:3,6:9]=-.5*R@hat(force)*dt**2;A[:3,9:12]=-.5*R*dt**2;A[:3,15:18]=.5*np.eye(3)*dt**2
  A[3:6,6:9]=-R@hat(force)*dt;A[3:6,9:12]=-R*dt;A[3:6,15:18]=np.eye(3)*dt;A[6:9,6:9]=D.T;A[6:9,12:15]=-J*dt
  Q=np.zeros((18,18));qa=self.noise['accel_density']**2;qw=self.noise['gyro_density']**2
  Q[:3,:3]=np.eye(3)*qa*dt**3/3;Q[:3,3:6]=Q[3:6,:3]=np.eye(3)*qa*dt**2/2;Q[3:6,3:6]=np.eye(3)*qa*dt;Q[6:9,6:9]=qw*dt*J@J.T
  Q[9:12,9:12]=np.eye(3)*self.noise['accel_bias_walk']**2*dt;Q[12:15,12:15]=np.eye(3)*self.noise['gyro_bias_walk']**2*dt
  return A,Q,D,force
 def predict(self,dt,w,f):
  if not np.isfinite(dt) or dt<=0 or not np.isfinite(np.r_[w,f]).all():raise ValueError('Finite SI IMU and positive dt required')
  if self.age+dt>self.cfg.max_prediction_s+1e-6:raise PredictionExpired('Visual update deadline exceeded; reanchor at next valid visual pose')
  A,Q,D,force=self.transition(dt,w,f);a=self.R@force+self.g;self.p+=self.v*dt+.5*a*dt**2;self.v+=a*dt;self.R=self.R@D;self.P=A@self.P@A.T+Q;self.P=.5*(self.P+self.P.T);self.age+=dt;self.stats['predict_steps']+=1
  if not np.isfinite(self.P).all() or not np.isfinite(self.p).all():raise FloatingPointError('Nonfinite filter propagation')
 def residual(self,Rvis,pvis):return np.r_[np.asarray(pvis)-self.p,Rotation.from_matrix(self.R.T@Rvis).as_rotvec()]
 def visual_model(self,Rvis,pvis):
  residual=self.residual(Rvis,pvis);H=np.zeros((6,18));H[:3,:3]=np.eye(3);H[3:,6:9]=jl_inv(residual[3:]);V=np.diag([self.cfg.position_sigma_m**2]*3+[self.cfg.rotation_sigma_rad**2]*3)
  return residual,H,V
 def reanchor(self,Rvis,pvis,vvis,reason):
  self.R=np.array(Rvis,float);self.p=np.array(pvis,float);self.v=np.array(vvis,float);self.ba=self.seed_ba.copy();self.bg=self.seed_bg.copy();self.g=self.seed_g.copy();self.P=self.initial_covariance();self.age=0.;self.stats['resets']+=1;self.stats[reason+'_resets']+=1;self.last=dict(action='visual_reanchor',reason=reason,nis=self.last.get('nis',0.))
 def correct(self,Rvis,pvis,vvis):
  residual,H,V=self.visual_model(Rvis,pvis);S=H@self.P@H.T+V;nis=float(residual@np.linalg.solve(S,residual));self.stats['max_nis']=max(self.stats['max_nis'],nis);self.last=dict(nis=nis,position_innovation_m=float(np.linalg.norm(residual[:3])),rotation_innovation_rad=float(np.linalg.norm(residual[3:])))
  # No track-quality channel is available. A large disagreement is NOT grounds
  # for rejecting visual and letting unchecked inertial position take over.
  if nis>self.cfg.nis_limit:self.reanchor(Rvis,pvis,vvis,'nis');return self.last
  if np.linalg.norm(residual[:3])>self.cfg.max_pose_separation_m or np.linalg.norm(residual[3:])>self.cfg.max_rotation_separation_rad:self.reanchor(Rvis,pvis,vvis,'bound');return self.last
  K=np.linalg.solve(S,H@self.P).T;dx=K@residual;new_ba=self.ba+dx[9:12];new_bg=self.bg+dx[12:15];new_g=self.g+dx[15:18];new_g*=9.80665/np.linalg.norm(new_g)
  angle=np.arccos(np.clip(new_g@self.seed_g/9.80665**2,-1,1))
  if np.linalg.norm(new_ba)>self.cfg.max_accel_bias_m_s2 or np.linalg.norm(new_bg)>self.cfg.max_gyro_bias_rad_s or angle>self.cfg.max_gravity_seed_angle_rad:self.reanchor(Rvis,pvis,vvis,'bound');return self.last
  B=np.eye(18)-K@H;P=B@self.P@B.T+K@V@K.T;reset=np.eye(18);reset[6:9,6:9]=jr(dx[6:9]);u=new_g/np.linalg.norm(new_g);reset[15:18,15:18]=9.80665/np.linalg.norm(self.g+dx[15:18])*(np.eye(3)-np.outer(u,u));self.P=reset@P@reset.T;self.P=.5*(self.P+self.P.T)
  self.p+=dx[:3];self.v+=dx[3:6];self.R=self.R@Rotation.from_rotvec(dx[6:9]).as_matrix();self.ba=new_ba;self.bg=new_bg;self.g=new_g;self.age=0.;self.stats['updates']+=1;self.last['action']='kalman_update'
  if np.linalg.norm(self.p-pvis)>self.cfg.max_pose_separation_m or np.linalg.norm(Rotation.from_matrix(self.R.T@Rvis).as_rotvec())>self.cfg.max_rotation_separation_rad:self.reanchor(Rvis,pvis,vvis,'bound')
  return self.last
 def config(self):return asdict(self.cfg)


def save_trajectory(path,t,p,R):
 """TUM body/camera trajectory with lossless float64 epoch timestamps."""
 values=np.column_stack([t,p,Rotation.from_matrix(R).as_quat()])
 if not np.isfinite(values).all() or np.any(np.diff(values[:,0])<=0):raise ValueError('Finite strictly increasing trajectory required')
 np.savetxt(path,values,fmt='%.17g')
