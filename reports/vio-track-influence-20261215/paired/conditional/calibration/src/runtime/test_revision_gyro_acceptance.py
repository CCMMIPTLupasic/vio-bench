import numpy as np
from pathlib import Path
from test_gyro_bias_ba import fixture

def test_full_nonlinear_cost_vetoes_joint_pose_bias_step(tmp_path):
 backend,t,T,b=fixture(tmp_path);bias=backend.bias.copy();n=6*(len(t)-1);calls=[]
 def objective(alpha,dx):
  calls.append(alpha);return 1e15*alpha**2
 backend.visual_energy=objective
 result=backend.solve(T,t,1,np.eye(n)*1e5,np.zeros(n))
 assert backend.accepted_alpha==0
 assert np.array_equal(result,np.zeros((len(t)-1,6)))
 assert np.array_equal(backend.bias,bias)
 assert len(calls)>5
 assert 'Full nonlinear' in backend.summary['energy_scope']
