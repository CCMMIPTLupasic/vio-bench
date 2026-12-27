"""Exact SO3 gyro BA factor, explicit calibration and covariance; no pose seeding."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from gyro_tracks import CameraGyro
from imu_preintegration import inverse_right_jacobian


def load_sidecar(path):
 cfg=json.loads(Path(path).read_text())
 if cfg.get('schema')!='vio-bench.imu-sidecar.v1':raise ValueError('Expected explicit IMU sidecar schema')
 imu=np.loadtxt(cfg['imu_csv'],delimiter=',',comments='#',ndmin=2)
 gyro=CameraGyro(imu[:,0]/1e9,imu[:,1:4],cfg['T_imu_cam'],bias_rad_s=cfg['gyro_bias_rad_s'],time_offset_s=cfg['time_offset_s'],max_gap_s=cfg['max_gap_s'])
 for key in ['gyro_density','gyro_bias_sigma']:
  if not np.isfinite(cfg[key]) or cfg[key]<=0:raise ValueError('Positive assumed gyro covariance required')
 if not np.isfinite(cfg['rotation_floor_rad']) or cfg['rotation_floor_rad']<0:raise ValueError('Nonnegative gyro rotation noise floor required')
 return cfg,imu,gyro


def residual_jacobians(Ri,Rj,Rm):
 E=Rm.T@Rj@Ri.T;e=Rotation.from_matrix(E).as_rotvec()
 return e,-inverse_right_jacobian(e),inverse_right_jacobian(-e)@Rm.T


class RotationPrior:
 def __init__(self,path,times,out):
  self.config,self.imu,self.gyro=load_sidecar(path);self.t=np.asarray(times,float);self.out=Path(out)
  self.R=[self.gyro.relative(a,b) for a,b in zip(self.t[:-1],self.t[1:])]
  dt=np.diff(self.t);c=self.config
  self.variance=c['gyro_density']**2*dt+c['gyro_bias_sigma']**2*dt**2+c['rotation_floor_rad']**2
  self.summary=dict(calls=0,edges_used=0,available=sum(r is not None for r in self.R),intervals=len(self.R),pose_seed=False,accelerometer_used=False,bias_policy='explicit fixed value',noise='assumed density+fixed bias uncertainty+floor')
  if self.summary['available']==0:raise ValueError('No gyro overlap')

 def add(self,B,vv,poses,fixedp,n):
  import torch
  q=poses.data[0,:fixedp+n,3:7].detach().cpu().double().numpy();Rs=Rotation.from_quat(q).as_matrix();errors=[];used=0
  for i in range(max(fixedp-1,0),fixedp+n-1):
   Rm=self.R[i]
   if Rm is None:continue
   e,Ji,Jj=residual_jacobians(Rs[i],Rs[i+1],Rm);W=1/self.variance[i];errors.append(float(np.linalg.norm(e)));used+=1
   for x,Jx in [(i-fixedp,Ji),(i+1-fixedp,Jj)]:
    if x<0:continue
    vv[0,x,0,3:6,0]-=torch.as_tensor(W*Jx.T@e,device=B.device,dtype=B.dtype)
    for y,Jy in [(i-fixedp,Ji),(i+1-fixedp,Jj)]:
     if y>=0:B[0,x,y,3:6,3:6]+=torch.as_tensor(W*Jx.T@Jy,device=B.device,dtype=B.dtype)
  self.summary.update(calls=self.summary['calls']+1,edges_used=self.summary['edges_used']+used,last_edges=used,last_residual_median_deg=float(np.rad2deg(np.median(errors))) if errors else None)
  # Small summary only; don't save large state inside the BA hot loop.

 def save(self):
  (self.out/'imu_rotation_summary.json').write_text(json.dumps(dict(summary=self.summary,config=self.config),indent=2))
