"""Experimental weak neural priors only where birth stereo depth is missing.

Tracked target-depth provider remains byte-for-byte stereo-only. UniDepth's
confidence ranks predicted log error within an image; smaller is better. It is
not a calibrated variance. The 25% relative noise floor below is a hypothesis.
"""
import json,sys,time
from pathlib import Path
import cv2,numpy as np,torch

class BirthCompletion:
 def __init__(self,intrinsics,zmax,out,mode):
  assert mode in ('mono_raw','mono_stereo')
  h=Path(__file__).resolve().parent;sys.path.insert(0,str(h/'unidepth-src'))
  from unidepth.models import UniDepthV2
  self.model=UniDepthV2.from_pretrained(str(h/'depth-models/unidepth-vits'),local_files_only=True).cuda().eval()
  self.K=torch.tensor([[intrinsics['fx'],0,intrinsics['cx']],[0,intrinsics['fy'],intrinsics['cy']],[0,0,1.]],device='cuda',dtype=torch.float32)
  self.zmax=zmax;self.mode=mode;self.log=(Path(out)/'birth_completion_history.jsonl').open('w',buffering=1)

 def complete(self,image_path,rho,precision,stamp):
  start=time.perf_counter();rgb=cv2.cvtColor(cv2.imread(str(image_path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
  with torch.inference_mode():
   pred=self.model.infer(torch.as_tensor(rgb,device='cuda').permute(2,0,1),self.K)
   depth=pred['depth'].float().cpu().numpy().squeeze();error=pred['confidence'].float().cpu().numpy().squeeze()
  assert depth.shape==rho.shape==precision.shape
  valid=np.isfinite(depth)&(depth>.2)&np.isfinite(error)
  cutoff=float(np.median(error[valid])) if valid.any() else -np.inf
  good=valid&(error<=cutoff);scale=1.;spread=None;support=0;allow=True
  if self.mode=='mono_stereo':
   # Fixed raster subsampling prevents dense near-identical pixels dominating.
   sample=np.zeros_like(good);sample[::8,::8]=True
   support_mask=sample&good&(precision>0)&np.isfinite(rho)&(rho>0)
   support=int(support_mask.sum());allow=support>=30
   if allow:
    residual=np.log(1/(rho[support_mask]*depth[support_mask]))
    center=float(np.median(residual));spread=float(1.4826*np.median(np.abs(residual-center)))
    scale=float(np.exp(center));allow=.5<=scale<=2 and spread<.25
  z=depth*scale
  missing=(precision<=0)|~np.isfinite(rho)|(rho<=0)
  fill=missing&good&(z>.2)&(z<self.zmax)&allow
  result=rho.copy();weight=precision.copy();result[fill]=1/z[fill]
  relative_sigma=float(np.hypot(.25,spread or 0))
  weight[fill]=1/(relative_sigma*result[fill])**2
  assert np.array_equal(result[~missing],rho[~missing]) and np.array_equal(weight[~missing],precision[~missing])
  self.research_fill=fill.copy();self.research_stamp=int(stamp)
  self.log.write(json.dumps(dict(timestamp_ns=int(stamp),mode=self.mode,filled_pixels=int(fill.sum()),stereo_valid_pixels=int((precision>0).sum()),alignment_support=support,alignment_scale=scale,alignment_log_MAD=spread,alignment_accepted=bool(allow),neural_error_ranking_max=cutoff,relative_sigma_heuristic=relative_sigma,wall_s=time.perf_counter()-start,target_depth_factors_neural=False))+'\n')
  return result,weight
