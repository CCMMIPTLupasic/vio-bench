"""Small CPU-only calibration probe. Uses left/right images, timestamps and IMU only."""
from pathlib import Path
import cv2,numpy as np,yaml,sys,time,json,hashlib
from bias_tracks import relative_rotation,ray_fit,robust,parallax
from clearml import Task
cv2.setNumThreads(1)
root=Path.cwd().parent
def get_input(ds):
 p=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel') if ds=='m3ed' else root/('m3ed-'+ds)/'images'
 meta=yaml.safe_load((p/'intrinsics.yaml').read_text())
 K=np.array([[meta['fx'],0,meta['cx']],[0,meta['fy'],meta['cy']],[0,0,1.]])
 T=np.asarray(meta['T_imu_rect'])
 rows=[s.split(',') for s in (p/'mav0/cam0/data.csv').read_text().splitlines() if s and not s.startswith('#')]
 imu=np.loadtxt(p/'mav0/imu0/data.csv',comments='#',delimiter=',')
 return p,K,T,rows,imu[:,0]*1.e-9,imu[:,1:4]

def lk(X,Y,A,B=None):
 cfg=dict(winSize=(17,17),maxLevel=3 if B is None else 0,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,.01))
 U,status,_=cv2.calcOpticalFlowPyrLK(X,Y,A,A.copy() if B is None else B.copy(),**cfg)
 V,st,_=cv2.calcOpticalFlowPyrLK(Y,X,U,A.copy(),**cfg)
 mask=(status[:,0]>0)&(st[:,0]>0)&(np.linalg.norm(V-A,axis=1)<.4)
 return U,mask&(U>12).all(1)&(U<[X.shape[1]-12,X.shape[0]-12]).all(1)

def read_evidence(a,b,disp,K,R):
 A=cv2.goodFeaturesToTrack(a,700,.005,10,blockSize=5)
 if A is None or len(A)<40:return
 A=A[:,0]
 u,v=A.astype(int).T
 keep=(disp[v,u]>.5)&(disp[v,u]<64)&(A>12).all(1)&(A<[a.shape[1]-12,a.shape[0]-12]).all(1)
 A=A[keep]
 if len(A)<30:return
 B,ok=lk(a,b,A)
 A=A[ok];B=B[ok]
 if len(A)<20:return
 A,B=A.astype(float),B.astype(float)
 u,v=A.astype(int).T
 d=disp[v,u]
 x,e,q,l=parallax(A,B,np.ones(len(A)),K,R)
 return np.c_[A,B,d,x,e,q,l]
def process(ds,step):
 p,K,T,rows,stamps,omega=get_input(ds)
 matcher=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
 flow=[];stereo=[]
 for k in range(0,len(rows)-1,step):
  t0,t1=[int(rows[j][0])*1.e-9 for j in (k,k+1)]
  R=relative_rotation(t0,t1,stamps,omega,T)
  if R is None:continue
  L,U,B=[cv2.imread(str(p/f'mav0/cam{i}/data'/rows[j][1]),0) for i,j in [(0,k),(1,k),(0,k+1)]]
  d=matcher.compute(L,U).astype('f')/16.
  for f,reverse in [(read_evidence(L,B,d,K,R),0)]:
   if f is not None:flow.append(np.c_[np.full(len(f),k),f])
  corners=cv2.goodFeaturesToTrack(L,900,.005,9,blockSize=5)
  if corners is None:continue
  A=corners[:,0];u,v=A.astype(int).T
  take=(d[v,u]>.5)&(d[v,u]<64)
  if take.sum()<20:continue
  A=A[take];X=A.copy();X[:,0]-=d[v[take],u[take]]
  C,ok=lk(L,U,A,X)
  if ok.any():stereo.append(np.c_[np.full(ok.sum(),k),A[ok],d[v[take],u[take]][ok],(A-C)[ok]])
  if k%(step*100)==0:print('at',k,len(rows),len(flow),len(stereo),flush=True)
 a,b=[np.concatenate(x).astype('f') for x in (flow,stereo)]
 print('DONE',ds,a.shape,b.shape)
 np.savez_compressed(ds+'.npz',flow=a,stereo=b,K=K)
 return dict(ds=ds,flow=len(a),stereo=len(b))
if __name__=='__main__':
 ds=sys.argv[1]
 task=Task.init(project_name='vio-bench/twig-calibration-20261216',task_name=Path.cwd().name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
 try:
  task.set_parameters({'name':ds,'stride':2,'method':'KLT adjacent frame consistency without reference','sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
  result=process(ds,2)
  result['task']=task.id
  Path('summary.json').write_text(json.dumps(result))
  task.upload_artifact('summary',result,wait_on_upload=True)
 finally:task.close()
