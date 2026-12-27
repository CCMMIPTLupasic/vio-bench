"""Measure registered sensor depth and visual tracks without reference poses."""
from pathlib import Path
import cv2,numpy as np,yaml,sys,time,json,hashlib
from clearml import Task
from grass import ROOT,CASES,sha,Reader,get_typestore,Stores,depth_png
from bias_tracks import relative_rotation
from registered_depth import inverse_depth_prior
cv2.setNumThreads(1)
def stream(ds):
 name=CASES[ds]
 src=ROOT/'prepared'/name
 manifest=json.loads((src/'manifest.json').read_text())
 assert manifest['source_bag']['official_sha256_verified'] and sha(src/'calibration.yaml')==manifest['calibration_sha256']
 c=yaml.safe_load((src/'calibration.yaml').read_text())
 cam=c['camera'];fx,fy,cx,cy=cam['intrinsics']
 K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
 T=np.asarray(c['T_imu_camera'])
 imu=np.loadtxt(src/'mav0/imu0/data.csv',delimiter=',')
 images=[(int(t),path) for t,path in (line.strip().split(',') for line in (src/'mav0/cam0/data.csv').read_text().splitlines() if not line.startswith('#'))][2::3]
 store=get_typestore(Stores.ROS1_NOETIC)
 lookup={t:j for j,(t,_) in enumerate(images)}
 samples=[];sequence=[];counts=[];cache={}
 with Reader(ROOT/'raw_ros1'/(name+'.bag')) as reader:
  cc=[c for c in reader.connections if c.topic=='/camera/aligned_depth_to_color/image_raw/compressedDepth']
  assert len(cc)==1
  for conn,_,raw in reader.messages(connections=cc):
   m=store.deserialize_ros1(raw,conn.msgtype)
   t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
   if t not in lookup:continue
   j=lookup[t]
   if j%6 not in (0,1,4):continue
   assert m.header.frame_id==cam['frame_id']
   L=cv2.imread(str(src/'mav0/cam0/data'/images[j][1]),0)
   z=depth_png(m)*.001
   rho,_=inverse_depth_prior(z,z_min=.3,z_max=10.,sigma_abs_m=.03,sigma_rel=.02)
   if j%6==0:
    cache[j]=(L,rho)
    if j%600==0:print(j,len(images),len(samples),flush=True)
    continue
   i=j-j%6
   if i not in cache:continue
   X,U=cache[i]
   if j%6==4:del cache[i]
   A=cv2.goodFeaturesToTrack(X,700,.005,10,blockSize=5)
   if A is None:continue
   A=A[:,0]
   u,v=A.astype(int).T
   A=A[(U[v,u]>0)&(A>14).all(1)&(A<[626,466]).all(1)]
   if len(A)<12:continue
   cfg=dict(winSize=(17,17),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
   B,ok,_=cv2.calcOpticalFlowPyrLK(X,L,A,A.copy(),**cfg)
   C,g,_=cv2.calcOpticalFlowPyrLK(L,X,B,A.copy(),**cfg)
   fit=(ok[:,0]>0)&(g[:,0]>0)&(np.linalg.norm(C-A,axis=1)<.5)&(B>13).all(1)&(B<[627,467]).all(1)
   A=A[fit];B=B[fit]
   if len(A)<12:continue
   R=relative_rotation(images[i][0]*1.e-9,t*1.e-9,imu[:,0]*1.e-9,imu[:,1:4],T)
   if R is None:continue
   x,y=A.astype(int).T;u,v=np.rint(B).astype(int).T
   samples.append(np.c_[np.full(len(A),len(sequence)),A,B,U[y,x],rho[v,u]].astype('f'))
   sequence.append([i,j,*R.flatten()]);counts.append(len(A))
 out=np.concatenate(samples)
 np.savez_compressed(ds+'.npz',samples=out,sequence=sequence,K=K)
 result=dict(name=name,pairs=len(sequence),tracks=len(out),with_both=int((out[:,6]>0).sum()))
 print(result,flush=True)
 return result
if __name__=='__main__':
 task=Task.init(project_name='vio-bench/twig-calibration-20261216',task_name=Path.cwd().name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
 try:
  task.set_parameters({'name':sys.argv[1:],'stride':6,'method':'registered Z pairs, 0.1 and 0.4 s, forward and reverse KLT check','sha256':sha(Path(__file__))})
  result={ds:stream(ds) for ds in sys.argv[1:]}
  result['task']=task.id
  Path('summary.json').write_text(json.dumps(result))
  task.upload_artifact('summary',result,wait_on_upload=True)
 finally:task.close()
