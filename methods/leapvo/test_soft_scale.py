import unittest,math
import numpy as np
from scipy.linalg import block_diag
from soft_scale import stereo_linearization,solve_reduced

class SoftScaleTests(unittest.TestCase):
 def test_stereo_jacobian_with_changing_scale_finite_difference(self):
  rho=np.array([.1,.3]);prior=np.array([.12,.29]);weight=np.array([4.,9.]);ell=.13;mu=.08;sigma=.2
  f=stereo_linearization(rho,prior,weight,ell,mu,sigma);eps=1e-6
  fun=lambda d,l:np.r_[np.sqrt(weight)*(np.exp(l)*d-prior),(l-mu)/sigma]
  r=fun(rho,ell);J=np.column_stack([(fun(rho+np.eye(2)[i]*eps,ell)-fun(rho-np.eye(2)[i]*eps,ell))/(2*eps) for i in range(2)]+[(fun(rho,ell+eps)-fun(rho,ell-eps))/(2*eps)])
  H=J.T@J;g=-J.T@r
  np.testing.assert_allclose(np.diag(H)[:2],f['depth_weight'],rtol=1e-9);np.testing.assert_allclose(H[:2,-1],f['cross'],rtol=1e-9)
  np.testing.assert_allclose(H[-1,-1],f['scale_H'],rtol=1e-9);np.testing.assert_allclose(g[:2],f['depth_rhs'],atol=1e-10);self.assertAlmostEqual(g[-1],f['scale_rhs'],places=8)
 def test_schur_equals_dense_joint_pose_depth_scale_solution(self):
  rng=np.random.default_rng(7);n=12;m=9;A=rng.normal(size=(80,n));D=rng.normal(size=(80,m));r=rng.normal(size=80)
  H=A.T@A;E=A.T@D;C=np.sum(D*D,axis=0)+.01
  # Match independent depth blocks of the real patch BA.
  C=np.maximum(C,np.sum(abs(E),axis=0)+100);g=A.T@r;w=D.T@r
  f=stereo_linearization(rng.uniform(.1,.4,m),rng.uniform(.1,.4,m),rng.uniform(1,10,m),.1,.08,.05)
  C+=f['depth_weight'];w+=f['depth_rhs'];Q=1/C;S=H-(E*Q)@E.T;y=g-E@(Q*w);ep=10.;lm=1e-4
  dx,dz,de=solve_reduced(S,y,E,Q,w,f['cross'],f['scale_H'],f['scale_rhs'],ep,lm)
  full=np.block([[H+np.diag(ep+lm*np.diag(S)),E,np.zeros((n,1))],[E.T,np.diag(C),f['cross'][:,None]],[np.zeros((1,n)),f['cross'][None,:],np.array([[f['scale_H']+1e-9]])]])
  expected=np.linalg.solve(full,np.r_[g,w,f['scale_rhs']]);np.testing.assert_allclose(np.r_[dx,dz,de],expected,atol=1e-12)
 def test_shared_uncertainty_is_not_independent_per_point(self):
  # With free depths, stereo alone cannot distinguish ell from rho. Adding
  # many points must not erase the one shared scale-prior variance.
  for m in (1,100,1000):
   f=stereo_linearization(np.full(m,.2),np.full(m,.2),np.full(m,4.),0.,0.,.1)
   info=f['scale_H']-np.sum(f['cross']**2/f['depth_weight']);self.assertAlmostEqual(info,100.,places=9)
 def test_tight_scale_prior_matches_fixed_stereo_step(self):
  E=np.full((6,3),.01);Q=np.full(3,.2);w=np.array([.01,.02,.03]);S=np.eye(6);y=np.arange(6)*.01
  f=stereo_linearization(np.full(3,.2),np.full(3,.21),np.ones(3),0.,0.,1e-7)
  dx,dz,de=solve_reduced(S,y,E,Q,w,f['cross'],f['scale_H'],f['scale_rhs']);base=np.linalg.solve(S+np.eye(6)*100.0001,y)
  np.testing.assert_allclose(dx,base,atol=1e-13);self.assertLess(abs(de),1e-13)
 def test_structure_only_is_valid_scalar_system(self):
  f=stereo_linearization(np.array([.2]),np.array([.21]),np.array([10.]),0.,.1,.1)
  dx,dz,de=solve_reduced(np.zeros((0,0)),np.zeros(0),np.zeros((0,1)),np.array([1/11]),f['depth_rhs'],f['cross'],f['scale_H'],f['scale_rhs'])
  self.assertEqual(len(dx),0);self.assertTrue(np.isfinite(dz).all());self.assertTrue(math.isfinite(de))

if __name__=='__main__':unittest.main()

class NormalStabilityTests(unittest.TestCase):
 def test_tiny_negative_normal_eigenvalue_is_diagnosed_and_stabilized(self):
  S=np.diag([-1e-6,1.,1.,1.,1.,1.]);info={}
  dx,dz,de=solve_reduced(S,np.ones(6)*1e-8,np.zeros((6,1)),np.ones(1),np.zeros(1),np.zeros(1),100.,0.,ep=0.,lm=0.,diagnostics=info)
  self.assertTrue(np.isfinite(dx).all());self.assertGreater(info['normalized_ridge'],0);self.assertFalse(info['materially_indefinite'])
 def test_materially_indefinite_system_fails_explicitly(self):
  S=np.diag([-1.,1.,1.,1.,1.,1.])
  with self.assertRaises(np.linalg.LinAlgError):solve_reduced(S,np.zeros(6),np.zeros((6,1)),np.ones(1),np.zeros(1),np.zeros(1),100.,0.,ep=0.,lm=0.)

class ActiveScaleBoundTests(unittest.TestCase):
 def test_active_set_matches_independent_bounded_least_squares(self):
  from scipy.optimize import lsq_linear
  S=np.eye(6)*2;E=np.full((6,2),.05);Q=np.array([.2,.3]);w=np.array([.03,-.02]);F=np.array([.1,.2]);y=np.arange(6)*.1+.1;scaleH=100.;scaleRhs=-1000.;ep=10.;lm=1e-4
  dx,dz,de=solve_reduced(S,y,E,Q,w,F,scaleH,scaleRhs,ep,lm,scale_step_bounds=(-.1,.2))
  Hpose=S+(E*Q)@E.T+np.diag(ep+lm*np.diag(S));full=np.block([[Hpose,E,np.zeros((6,1))],[E.T,np.diag(1/Q),F[:,None]],[np.zeros((1,6)),F[None,:],np.array([[scaleH+1e-9]])]]);rhs=np.r_[y+E@(Q*w),w,scaleRhs]
  L=np.linalg.cholesky(full);ref=lsq_linear(L.T,np.linalg.solve(L,rhs),bounds=(np.r_[np.full(8,-np.inf),-.1],np.r_[np.full(8,np.inf),.2]),tol=1e-13,lsmr_tol=1e-13,max_iter=200)
  self.assertTrue(ref.success);np.testing.assert_allclose(np.r_[dx,dz,de],ref.x,atol=1e-9);self.assertGreater(np.linalg.norm(dx),0)
