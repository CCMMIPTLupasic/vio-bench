"""CPU-only tensor/actual-BA adapter contract; no model or CUDA initialization."""
import ast,copy,json,math,os,tempfile,types,unittest
from pathlib import Path
import numpy as np
import torch
from soft_scale import replay_snapshot
ROOT=Path(__file__).resolve().parents[2]

def ba_factory(path):
 tree=ast.parse(Path(path).read_text());body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('make_ba','joint_imu_active')]
 ns=dict(torch=torch,np=np,math=math,os=os,json=json);exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns);return ns['make_ba']

def helpers(coords,valid,Ji,Jj,Jz):
 def mat(src,i,j,n,m):
  out=torch.zeros((1,n*m,src.shape[-2],src.shape[-1]),dtype=src.dtype);keep=(i>=0)&(i<n)&(j>=0)&(j<m)
  out.index_add_(1,(i[keep]*m+j[keep]),src[:,keep]);return out
 def vec(src,i,n):
  out=torch.zeros((1,n,src.shape[-2],src.shape[-1]),dtype=src.dtype);keep=(i>=0)&(i<n);out.index_add_(1,i[keep],src[:,keep]);return out
 def mm(a,b):return torch.einsum('bikac,bkjcd->bijad',a,b)
 def solve(S,y,ep,lm):
  n=S.shape[1];A=S[0].permute(0,2,1,3).reshape(n*6,n*6);g=y.reshape(-1)
  return torch.linalg.solve(A+torch.diag(ep+lm*torch.diag(A)),g).reshape(1,n,1,6,1)
 def retract(d,dz,k):
  result=d.clone();result[:,k]+=dz;return result
 return types.SimpleNamespace(safe_scatter_add_mat=mat,safe_scatter_add_vec=vec,block_matmul=mm,block_solve=solve,disp_retr=retract,pose_retr=lambda p,dx,k:dx,
  pops=types.SimpleNamespace(transform=lambda *a,**k:(coords.clone(),valid.clone(),(Ji,Jj,Jz))),compute_kernel_weight=lambda r,loss:torch.ones_like(r))


class ActualBATensorTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);rng=np.random.default_rng(1);T=lambda a:torch.as_tensor(a,dtype=torch.float64)
  self.ii=torch.tensor([0,0,1,1,0,1,1,0]);self.jj=torch.tensor([1,2,2,2,1,2,2,2]);self.kk=torch.tensor([0,1,2,3,2,1,0,3]);e=len(self.ii);self.m=4
  coords=torch.full((1,e,1,1,2),10.,dtype=torch.float64);valid=torch.ones(1,e,dtype=torch.float64);Ji=T(rng.normal(size=(1,e,2,6))*.1);Jj=T(rng.normal(size=(1,e,2,6))*.1);Jz=T(rng.normal(size=(1,e,2,1))*.1)
  residual=T(rng.normal(size=(1,e,2))*.01);weights=T(rng.uniform(.2,1,(1,e,2)));prior=T([.21,.31,.26,.36]);dw=T([10.,9.,8.,7.]);rho=T([.2,.3,.25,.35])
  self.patches=torch.zeros(1,self.m,3,1,1,dtype=torch.float64);self.patches[0,:,2,0,0]=rho
  self.slam=types.SimpleNamespace(counter=3,tlist=[0.,15.,30.],dprior_=prior,dprior_w_=dw,depth_prior=True,gyro_prior=False)
  self.mod=helpers(coords,valid,Ji,Jj,Jz);self.args=(None,self.patches,None,coords[:,:,0,0]+residual,weights,.01,self.ii,self.jj,self.kk,[0,0,100,100])
  self.snapshot=dict(ii=self.ii.numpy(),jj=self.jj.numpy(),kk=self.kk.numpy(),point_ids=np.arange(self.m),Ji=Ji[0].numpy(),Jj=Jj[0].numpy(),Jz=Jz[0].numpy(),effective_weights=weights[0].numpy(),residual=residual[0].numpy(),point_uvrho=np.c_[np.zeros((self.m,2)),rho.numpy()],depth_prior=prior.numpy(),depth_prior_weight=dw.numpy(),n_poses=3,fixedp=1,ep=100.,lm=1e-4,lmbda=np.array(.01))
 def test_default_and_before_first_window_bitwise_equal_legacy(self):
  old=ba_factory(ROOT/'results/leapvo-adaptive-scale-20261107/leap_stereo_before.py');new=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')
  a=old(self.mod,copy.deepcopy(self.slam))(*self.args);b=new(self.mod,copy.deepcopy(self.slam))(*self.args)
  for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
  slam=copy.deepcopy(self.slam);slam.scale_schedule=types.SimpleNamespace(at=lambda t:dict(apply=False))
  c=new(self.mod,slam)(*self.args)
  for x,y in zip(a,c):self.assertTrue(torch.equal(x,y))
 def test_enabled_actual_BA_matches_independent_CPU_replay(self):
  slam=copy.deepcopy(self.slam);slam.scale_schedule=types.SimpleNamespace(at=lambda t:dict(apply=True,fused_log_mean=.08,fused_log_sigma=.05,confidence=.6));slam.adaptive_log_scale=0.
  with tempfile.TemporaryDirectory() as tmp:
   slam.scale_out=tmp;pose,patches=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(self.mod,slam)(*self.args)
  ref=replay_snapshot(self.snapshot,0.,.08,.05)
  np.testing.assert_allclose(pose.numpy()[0],ref['delta_pose'],atol=1e-12);np.testing.assert_allclose(patches[0,:,2,0,0].numpy(),self.patches[0,:,2,0,0].numpy()+ref['delta_depth'],atol=1e-12)
  self.assertAlmostEqual(slam.adaptive_log_scale,ref['delta_log_scale'],places=12)
 def test_fp32_schur_failure_rebuilds_same_raw_rows_in_fp64(self):
  from soft_scale import torch_scale_step
  dtype=torch.float64;rho=torch.as_tensor(self.snapshot['point_uvrho'][:,2],dtype=dtype);prior=torch.as_tensor(self.snapshot['depth_prior'],dtype=dtype);weight=torch.as_tensor(self.snapshot['depth_prior_weight'],dtype=dtype)
  bad=-torch.eye(12,dtype=dtype)*1000;S=bad.reshape(2,6,2,6).permute(0,2,1,3).unsqueeze(0);y=torch.zeros(1,2,1,6,1,dtype=dtype);E=torch.zeros(1,2,self.m,6,1,dtype=dtype);Q=torch.ones(1,self.m,1,1,dtype=dtype);w=torch.zeros_like(Q);calls=[]
  def rebuild():calls.append(1);return self.snapshot
  dx,dz,ell=torch_scale_step(S,y,E,Q,w,rho,prior,weight,0.,.08,.05,100.,rebuild_snapshot=rebuild)
  ref=replay_snapshot(self.snapshot,0.,.08,.05);self.assertEqual(len(calls),1)
  np.testing.assert_allclose(dx.numpy().reshape(2,6),ref['delta_pose'],atol=1e-12);np.testing.assert_allclose(dz.numpy().reshape(-1),ref['delta_depth'],atol=1e-12);self.assertAlmostEqual(ell,ref['delta_log_scale'],places=12)
 def test_scale_at_lower_bound_does_not_freeze_pose_update(self):
  from soft_scale import torch_scale_step
  dtype=torch.float64;S=torch.eye(6,dtype=dtype).reshape(1,1,1,6,6);y=torch.ones(1,1,1,6,1,dtype=dtype);E=torch.zeros(1,1,1,6,1,dtype=dtype);Q=torch.ones(1,1,1,1,dtype=dtype);w=torch.zeros_like(Q);rho=torch.tensor([.2],dtype=dtype)
  dx,dz,ell=torch_scale_step(S,y,E,Q,w,rho,rho,torch.ones(1,dtype=dtype),-math.log(2),-2.,.01,100.)
  self.assertAlmostEqual(ell,-math.log(2),places=12);self.assertGreater(float(dx.norm()),.001)
 def test_structure_only_adapter(self):
  slam=copy.deepcopy(self.slam);slam.scale_schedule=types.SimpleNamespace(at=lambda t:dict(apply=True,fused_log_mean=.08,fused_log_sigma=.05,confidence=.6));slam.adaptive_log_scale=0.
  with tempfile.TemporaryDirectory() as tmp:
   slam.scale_out=tmp;pose,patches=ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(self.mod,slam)(*self.args,structure_only=True)
  self.assertIsNone(pose);self.assertTrue(torch.isfinite(patches).all());self.assertGreater(slam.adaptive_log_scale,0)
 def test_CUDA_not_initialized(self):self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
