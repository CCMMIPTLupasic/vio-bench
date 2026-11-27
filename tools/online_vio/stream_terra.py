"""Apply the fixed online heading module to emitted visual poses and recorded ZED gyro."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from heading import OnlineHeading,transform
root=Path(sys.argv[1])
base=root/'terrasentia/online'
cal=json.loads((root/'calibration/imu-calibration.json').read_text())
ic=np.array(cal['T_imu_cam']);ci=np.linalg.inv(ic)
chain=['base_link','zed2_base_link','zed2_camera_center','zed2_left_camera_frame','zed2_imu_link']
tf={(r['parent'],r['child']):np.array(r['T_parent_child']) for r in cal['recorded_TF']}
bi=np.eye(4)
for a,b in zip(chain,chain[1:]):bi=bi@tf[a,b]
events=[json.loads(x) for x in (base/'events.jsonl').read_text().splitlines()]
v,h=[np.loadtxt(base/k/'traj_tum.txt') for k in ('visual','heading')]
imu=np.loadtxt(root/'calibration/imu.csv.gz',delimiter=',',usecols=[0,1,2,3]);imu[:,0]/=1e9
core=OnlineHeading(events[0]['timestamp_s'],ic,bi[:3,:3].T@[0.,0.,1.])
i=k=0;result=[]
for e in events:
 t=e['timestamp_s']
 while i<len(imu) and imu[i,0]<=t:
  core.push_imu(imu[i,0],imu[i,1:]);i+=1
 # The archive omits pre-emission visual poses. Repeat the stationary initial
 # identity camera for this gate, and check the archived bias and emitted rotations.
 cam=np.eye(4)
 if e['emitted']:
  assert abs(v[k,0]-t)<1e-6
  cam=transform(Rotation.from_quat(v[k,4:]),v[k,1:4])
 out=core.update(t,None,cam@ci)
 if out is not None:
  assert e['emitted']
  T=out['heading']@ic
  result.append(np.r_[t,T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()]);k+=1
assert k==len(v)
result=np.array(result)
err=np.rad2deg((Rotation.from_quat(result[:,4:]).inv()*Rotation.from_quat(h[:,4:])).magnitude())
s=json.loads((base/'online-summary.json').read_text())
print('frames',k,'max_orientation_deg',err.max(),'bias_diff',np.linalg.norm(core.bias-s['gyro_bias_rad_s']))
assert err.max()<.001 and np.linalg.norm(core.bias-s['gyro_bias_rad_s'])<1e-12
np.savetxt(root/'corrected-terra-tum.txt',result,fmt='%.10f')
