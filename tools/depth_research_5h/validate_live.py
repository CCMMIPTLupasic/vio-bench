"""Independent checks of actual streamed scale outputs, no shared filter code."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-5h-20261204'
def rigid_rmse(x,y):
 a=x-x.mean(0);b=y-y.mean(0);u,_,v=np.linalg.svd(a.T@b)
 rotation=u@np.diag([1,1,np.linalg.det(u@v)])@v
 return float(np.sqrt(np.mean(np.sum((a@rotation-b)**2,axis=1))))
def validate():
 checks=[]
 for folder in sorted((D/'gpu/jobs/m3ed').glob('live_*/full')):
  if not (folder/'result.json').exists():continue
  r=json.loads((folder/'result.json').read_text());g=folder/'gyro_online'
  raw=np.loadtxt(g/'heading/traj_tum.txt',ndmin=2);scaled=np.loadtxt(g/'heading_scaled/traj_tum.txt',ndmin=2)
  updates=[json.loads(s) for s in (g/'heading_scaled/scale_updates.jsonl').read_text().splitlines()]
  anchors=[json.loads(s) for s in (g/'sparse_scale/stereo_windows.jsonl').read_text().splitlines()]
  assert np.array_equal(raw[:,0],scaled[:,0]) and np.array_equal(raw[:,4:],scaled[:,4:])
  assert np.all(np.diff(raw[:,0])>0) and np.isfinite(scaled).all()
  assert all(a['max_imu_time_used']<=a['end']+1e-8 and a['max_camera_time_used']==a['end'] for a in anchors)
  assert all(a['start']<a['end']<a['applied_after'] for a in updates)
  def reconstruct(n):
   out=raw[:n,1:4].copy();gain=1.;cursor=0
   for k in range(n-1):
    while cursor<len(updates) and updates[cursor]['applied_after']<=raw[k,0]+1e-8:
     gain=updates[cursor]['gain'];cursor+=1
    out[k+1]=out[k]+gain*(raw[k+1,1:4]-raw[k,1:4])
   return out
  np.testing.assert_allclose(reconstruct(len(raw)),scaled[:,1:4],rtol=0,atol=2e-8)
  for cut in (len(raw)//3,2*len(raw)//3):np.testing.assert_allclose(reconstruct(cut),scaled[:cut,1:4],rtol=0,atol=2e-8)
  matched=np.loadtxt(g/'heading_scaled/matched_position_eval.txt',ndmin=2)
  independent=rigid_rmse(matched[:,1:4],matched[:,4:7]);expected=r['methods']['heading_scaled']['common_gt_ape_se3_m']
  assert abs(independent-expected)<1e-8,(independent,expected)
  parent=D/'gpu/jobs/m3ed'/r['variant'][5:]/'full/gyro_online/heading/traj_tum.txt'
  same=parent.exists() and hashlib.sha256(parent.read_bytes()).digest()==hashlib.sha256((g/'heading/traj_tum.txt').read_bytes()).digest()
  if parent.exists():assert same,'Fresh stereo must not change BA/raw heading branch'
  checks.append(dict(variant=r['variant'],GT=len(matched),APE_independent_m=independent,raw_heading_unchanged=same,prefix_invariant=True,quaternions_unchanged=True,windows=len(anchors),updates=len(updates),no_future_camera_or_gyro=True))
 (D/'live-independent-check.json').write_text(json.dumps(checks,indent=2));return checks
if __name__=='__main__':print(json.dumps(validate(),indent=2))
