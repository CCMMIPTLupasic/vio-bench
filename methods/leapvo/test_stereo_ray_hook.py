"""Actual init_motion hook on CPU tensors, no cv2/model/CUDA imports."""
import ast,copy,json,math,os,tempfile,types,unittest
from pathlib import Path
import numpy as np,torch
from stereo_ray_calibration import RayCalibration
ROOT=Path(__file__).resolve().parents[2]
def hook(path,ns):
 tree=ast.parse(Path(path).read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');node=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='init_motion');exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns);return ns['init_motion']
def state(out,ray=None,variant='corrected'):
 M=3;patch=torch.zeros((1,M,3,1,1));patch[0,:,0,0,0]=torch.tensor([100.,300,550]);patch[0,:,1,0,0]=torch.tensor([100.,200,250]);slam=types.SimpleNamespace(n=0,is_initialized=True,depth_prior=True,gyro_prior=False,patches_=patch,dprior_=torch.zeros(M),dprior_w_=torch.zeros(M),frontend_query_valid=[torch.tensor([True,True,False])]);a=types.SimpleNamespace(initial_depth_seed=None,stereo_depth_scale=1.,stereo_ray_mode=variant,out=out,depth_prior_policy='baseline')
 return dict(torch=torch,np=np,json=json,os=os,math=math,slam=slam,a=a,ray_calibration=ray,ray_counts=dict(raw_candidates=0,common_valid=0,removed_nonphysical=0,frames=0),state={'invd':torch.full((376,672),.2)},w_d=7056.,M=M,Wd=672,H=376,Z_MIN=.3,zmax=21.,base_init_motion=lambda:None)
class RayHookTests(unittest.TestCase):
 def test_disabled_hook_bit_exact_to_saved_prechange_code(self):
  with tempfile.TemporaryDirectory() as out:
   a=state(out);b=state(out);hook(ROOT/'results/leapvo-local-scale-20261107/leap_stereo_before_ray.py',a)();hook(ROOT/'methods/leapvo/leap_stereo.py',b)()
   for key in ['patches_','dprior_','dprior_w_']:self.assertTrue(torch.equal(getattr(a['slam'],key),getattr(b['slam'],key)))
 def test_actual_hook_corrected_vs_control_preserves_same_gate_and_weights(self):
  T=np.eye(4);angle=-.005;T[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]];T[0,3]=-.12
  payload=dict(schema=1,reference='unchanged_left_rectified_pixels',K=[[350,0,335.5],[0,350,187.5],[0,0,1]],T_right_from_left=T.tolist(),raw_fB=42.)
  with tempfile.TemporaryDirectory() as out:
   a=state(out,RayCalibration(payload));b=state(out,RayCalibration(payload),'weights_gate_control');hook(ROOT/'methods/leapvo/leap_stereo.py',a)();hook(ROOT/'methods/leapvo/leap_stereo.py',b)()
   self.assertTrue(torch.equal(a['slam'].dprior_w_,b['slam'].dprior_w_));self.assertEqual(a['ray_counts'],b['ray_counts']);self.assertLess(float(a['slam'].dprior_[0]),float(b['slam'].dprior_[0]));self.assertEqual(float(a['slam'].dprior_w_[2]),0.)
 def test_CUDA_not_initialized(self):self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':unittest.main()
