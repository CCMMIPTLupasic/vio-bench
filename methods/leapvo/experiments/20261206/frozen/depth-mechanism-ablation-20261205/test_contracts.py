"""Cheap behavioral checks before remote interventions, CPU only."""
import sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]
H=Path(__file__).resolve().parent
if (H/'plan.json').exists():
 import json
 code=Path(json.loads((H/'plan.json').read_text())['code_root']);sys.path[:0]=[str(H),str(code/'methods/leapvo'),str(code)]
else:sys.path[:0]=[str(R/'results/depth-scale-trials-20261203/gpu'),str(R/'methods/leapvo')]
import numpy as np
import torch
from geometry_provider import transform
from factorial import intervene


def main():
 noise=dict(z_min=.3,z_max=31.72790723944052,sigma_abs_m=.03,sigma_rel=.02,edge_relative=.1,noise_model='disparity',sigma_disp_px=.5,stereo_fb=63.45581447888104)
 depth=np.full((7,7),40,np.float32);original=depth.copy()
 assert transform(depth,noise,1e6,'native')[1][3,3]==0
 for order in ('range_only','geometry_first'):
  rho,w=transform(depth,noise,1e6,order);assert w[3,3]>0
  assert abs(1/rho[3,3]-1/(1/40+1.5/noise['stereo_fb']))<1e-5
  assert not transform(np.full((7,7),200,np.float32),noise,1e6,order)[1].any()
 np.testing.assert_array_equal(depth,original)
 near=np.full((7,7),5,np.float32);a=transform(near,noise,1e6,'native')
 for order in ('range_only','geometry_first'):
  b=transform(near,noise,1e6,order);np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
 mixed=np.full((7,7),50,np.float32);mixed[:,4:]=60
 assert transform(mixed,noise,1e6,'range_only')[1][3,3]==0
 assert transform(mixed,noise,1e6,'geometry_first')[1][3,3]>0
 assert not transform(np.full((7,7),np.nan,np.float32),noise,1e6,'geometry_first')[1].any()
 for I in (False,True):
  for P in (False,True):
   initial=torch.tensor([.4,.7,.9],device='cpu')[:,None,None];prior=torch.tensor([.2,.3,0.],device='cpu');weights=torch.tensor([100.,10.,0.],device='cpu');neural=torch.tensor([False,True,False],device='cpu')
   patches=initial.clone();patches[:2]=prior[:2,None,None]
   intervene(patches,prior,weights,initial,neural,I,P)
   assert patches[0].item()==prior[0].item() and weights[0].item()==100
 print('CPU contracts passed: restoredmetricrange, unchanged common/native measurements, distinct edge ordering, four factorial switches')


if __name__=='__main__':main()
