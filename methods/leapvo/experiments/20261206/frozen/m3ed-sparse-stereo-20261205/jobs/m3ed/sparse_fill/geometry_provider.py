"""Private M3ED gate-order ablation, retaining original data/hash checks."""
import json
from pathlib import Path
import numpy as np
from online_depth import OnlineDepthSequence,M3ED
from rgbd_inputs import sha256,within
from registered_depth import inverse_depth_prior


def calibrate(rho,precision,noise):
 out=rho.copy();weight=precision.copy();mask=weight>0
 corrected=out[mask].astype(np.float64)+1.5/noise['stereo_fb']
 good=(corrected>1/noise['z_max'])&(corrected<1/noise['z_min'])
 out[mask]=np.where(good,corrected,0);weight[mask]=np.where(good,weight[mask],0)
 return out,weight


def transform(depth,noise,max_precision,order):
 if order=='native':return calibrate(*inverse_depth_prior(depth,**noise,max_precision=max_precision),noise)
 assert order in ('range_only','geometry_first')
 if order=='range_only':
  raw_noise=dict(noise);denom=1/noise['z_max']-1.5/noise['stereo_fb'];assert denom>0
  raw_noise['z_max']=1/denom
  return calibrate(*inverse_depth_prior(depth,**raw_noise,max_precision=max_precision),noise)
 positive=np.isfinite(depth)&(depth>0);raw=np.zeros_like(depth);raw[positive]=1./depth[positive]
 rho=np.zeros_like(depth);rho[positive]=raw[positive].astype(float)+1.5/noise['stereo_fb']
 corrected=np.full_like(depth,np.nan);corrected[positive]=1/rho[positive]
 _,precision=inverse_depth_prior(corrected,**noise,max_precision=max_precision)
 valid=(precision>0)&(rho>1/noise['z_max'])&(rho<1/noise['z_min'])
 rho[~valid]=0;precision[~valid]=0
 return rho,precision


class GeometryOrderSequence(OnlineDepthSequence):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  assert self.geometry==M3ED,'This gate-order adapter is only verified for the pinned M3ED source'
  self.order=json.loads(Path(__file__).with_name('setup.json').read_text())['geometry_order']
  self.identity['geometry_order']=self.order

 def load(self,timestamp_ns,image):
  if self.order=='native':return super().load(timestamp_ns,image)
  record=self._record(timestamp_ns,image)
  if record['path'] is None:
   if self.missing_policy=='error':raise ValueError('Missing synchronized depth')
   return np.zeros(self.shape,np.float32),np.zeros(self.shape,np.float32)
  assert abs(record['depth_timestamp_ns']-timestamp_ns)<=self.max_dt_ns
  path=within(self.root,record['path']);assert sha256(path)==record['sha256']
  with np.load(path,allow_pickle=False) as archive:depth=archive['depth_m']
  assert depth.shape==self.shape and depth.dtype==np.float32
  return transform(depth,self.noise,self.max_precision,self.order)
