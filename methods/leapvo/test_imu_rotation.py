import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from imu_rotation import residual_jacobians

class RotationFactorTests(unittest.TestCase):
 def test_exact_log_jacobians_for_large_nonzero_rotation(self):
  Ri=Rotation.from_rotvec([.2,-.3,.1]).as_matrix();Rj=Rotation.from_rotvec([-.4,.1,.2]).as_matrix();Rm=Rotation.from_rotvec([.1,.1,-.1]).as_matrix();r,A,B=residual_jacobians(Ri,Rj,Rm)
  eps=1e-6
  for pose,J in [('i',A),('j',B)]:
   for k in range(3):
    v=np.eye(3)[k]*eps;columns=[]
    for sign in [-1,1]:
     E=Rotation.from_rotvec(sign*v).as_matrix();columns.append(residual_jacobians(E@Ri if pose=='i' else Ri,E@Rj if pose=='j' else Rj,Rm)[0])
    np.testing.assert_allclose((columns[1]-columns[0])/(2*eps),J[:,k],atol=1e-8)
 def test_truth_has_zero_residual_and_gauge_invariance(self):
  Ri=Rotation.from_rotvec([.1,.2,-.3]).as_matrix();Rm=Rotation.from_rotvec([.3,-.1,.1]).as_matrix();Rj=Rm@Ri
  np.testing.assert_allclose(residual_jacobians(Ri,Rj,Rm)[0],0,atol=1e-12)
  Q=Rotation.from_rotvec([.5,.4,.3]).as_matrix()
  np.testing.assert_allclose(residual_jacobians(Ri@Q,Rj@Q,Rm)[0],0,atol=1e-12)
if __name__=='__main__':unittest.main()
