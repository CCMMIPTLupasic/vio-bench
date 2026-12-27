"""Diagnostic only. Transform sparse M3ED event camera depth into the rectified left OVC frame."""
from pathlib import Path
import sys,time,json,hashlib,yaml,os
from ranges import Remote,source
from scipy.spatial.transform import Rotation,Slerp
from clearml import Task
import numpy as np,cv2,h5py
cv2.setNumThreads(1)
root=Path.cwd().parent
ds=sys.argv[1]
stride=int(sys.argv[2])
name={'m3ed':'car_forest_tree_tunnel','sand':'car_forest_sand_1','ponds':'car_forest_into_ponds_short','city':'car_urban_day_ucity_small_loop'}[ds]
tree=ds=='m3ed'
path=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel') if tree else root/('m3ed-'+ds)/'images'
def file(kind):
 fn=name+'_'+kind+'.h5'
 p=Path('/srv/mlteam/workspace/m3ed')/name/fn
 return p if p.exists() else Remote(source(name)+'_'+kind+'.h5')
def run(task):
 info=yaml.safe_load((path/'intrinsics.yaml').read_text())
 K=np.array([[info['fx'],0,info['cx']],[0,info['fy'],info['cy']],[0,0,1.]])
 fb=info['fx']*info['baseline_m']
 rows=[s.split(',') for s in (path/'mav0/cam0/data.csv').read_text().splitlines() if s and not s.startswith('#')]
 R=np.eye(4);R[:3,:3]=np.asarray(info['T_imu_rect'])[:3,:3].T
 f=file('data')
 with h5py.File(f,'r') as a:
  cal=a['prophesee/left/calib']
  fx,fy,cx,cy=cal['intrinsics'][:]
  kp=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
  dist=cal['distortion_coeffs'][:]
  assert cal['distortion_model'][()].decode()=='radtan'
  T=np.linalg.inv(a['ovc/imu/calib/T_to_prophesee_left'][:]@np.array(info['T_imu_rect']))
  if 'R_rect_cam0' in info:
   R[:3,:3]=info['R_rect_cam0']
   np.testing.assert_allclose(T,R@np.linalg.inv(a['ovc/left/calib/T_to_prophesee_left'][:]),atol=1.e-6)
  ts=a["ovc/ts"][:][5400:8400:3]
  np.testing.assert_allclose(ts[:len(rows)],np.array([int(t)//1000 for t,_ in rows]),atol=1)
 h,w=info['height'],info['width']
 assert (h,w)==(400,640)
 params=dict(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
 sg=cv2.StereoSGBM_create(**params)
 out=[];counts=[];gen=np.random.default_rng(16)
 f=file('depth_gt')
 with h5py.File(f,'r') as dep:
  ts=dep['ts'][:]*1.e-6
  world=np.linalg.inv(dep['Cn_T_C0'][:])
  rg=Slerp(ts,Rotation.from_matrix(world[:,:3,:3]))
  depth=dep['depth/prophesee/left']
  print('input',name,len(rows),len(ts),fb,dep.attrs.get('version'),flush=True)
  for k in range(0,len(rows),stride):
   stamp,im=rows[k];t=int(stamp)*1.e-9
   if not ts[0]<=t<=ts[-1]:continue
   j=np.argmin(abs(ts-t))
   if abs(ts[j]-t)>.055:continue
   L,U=[cv2.imread(str(path/f'mav0/cam{i}/data'/im),0) for i in [0,1]]
   raw=sg.compute(L,U).astype(np.float32)/16.
   z=depth[j];v,u=np.nonzero(np.isfinite(z)&(z>.3)&(z<150))
   ray=cv2.undistortPoints(np.c_[u,v].astype(float)[:,None]+.5,kp,dist)[:,0]
   X=np.c_[ray,np.ones(len(ray))]*z[v,u,None]
   A=np.eye(4);A[:3,:3]=rg(t).as_matrix();A[:3,3]=[np.interp(t,ts,world[:,i,3]) for i in range(3)]
   J=T@np.linalg.inv(A)@world[j]
   X=X@J[:3,:3].T+J[:3,3]
   uv=X@K.T; x,y=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
   mask=(X[:,2]>.3)&(x>=0)&(x<w)&(y>=0)&(y<h)
   Z=np.full((h,w),np.inf,np.float32)
   np.minimum.at(Z,(y[mask],x[mask]),X[mask,2])
   mask=np.isfinite(Z)
   kernel=np.ones((3,3),np.uint8)
   support=cv2.filter2D(mask.astype(np.float32),-1,kernel)
   spread=cv2.dilate(np.where(mask,Z,0),kernel)/cv2.erode(Z,kernel)
   ok=(raw>.5)&mask&(Z>1)&(Z<40)
   ids=np.flatnonzero(ok)
   pick=gen.choice(ids,min(len(ids),1800),replace=False);y,x=np.unravel_index(pick,(h,w))
   if not len(x):continue
   # Compare an independent 2D local patch alignment with the same initial disparities.
   xy=np.c_[x,y].astype('f');start=xy.copy();start[:,0]-=raw[y,x]
   cfg=dict(winSize=(11,11),maxLevel=0,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
   m,good,_=cv2.calcOpticalFlowPyrLK(L,U,xy,start,**cfg)
   rev,g2,_=cv2.calcOpticalFlowPyrLK(U,L,m,xy.copy(),**cfg)
   lk=(good[:,0]>0)&(g2[:,0]>0)&(np.linalg.norm(rev-xy,axis=1)<.25)&(np.linalg.norm(m-xy,axis=1)<100)
   out.append(np.c_[x,y,raw[y,x],fb/Z[y,x],support[y,x],spread[y,x],xy-m,lk,np.full(len(x),k),np.full(len(x),t-ts[j])].astype('f'))
   counts.append((k,len(ids),len(x)))
   if len(counts)%40==0:
    print('sample',counts[-1],len(rows),flush=True)
    task.get_logger().report_scalar('audit','frames',len(counts),iteration=k)
 a=np.concatenate(out);delta=a[:,3]-a[:,2]
 stable=(a[:,4]>=5)&(a[:,5]<1.1)
 strict=stable&(a[:,8]>0)
 result=dict(name=name,n=len(a),stable=int(stable.sum()),frames=len(counts),fb=fb,etag=getattr(f,'etag','local'))
 for tag,m in [('all',np.ones_like(stable)),('stable',stable),('strict',strict)]:
  if m.any():
   result[tag+'_px']=float(np.median(delta[m]))
   result[tag+'_n']=int(m.sum())
   task.get_logger().report_scalar('bias_px',tag,result[tag+'_px'],iteration=len(rows))
 print('DONE',result)
 np.savez_compressed('samples.npz',a=a,counts=counts,fb=fb)
 Path('summary.json').write_text(json.dumps(result))
 task.upload_artifact('summary',result,wait_on_upload=True)
if not tree:
 for wait in range(500):
  if (path.parent/"ready").exists():break
  time.sleep(5)
 assert (path.parent/"ready").is_file()
task=Task.init(project_name='vio-bench/twig-calibration-20261216',task_name=Path.cwd().name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
print('task',task.id)
try:
 task.set_parameters({'input':name,'stride':stride,'method':'LiDAR projected to rectified OVC, SGBM, LK forward-backward','sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 run(task)
finally:task.close()
