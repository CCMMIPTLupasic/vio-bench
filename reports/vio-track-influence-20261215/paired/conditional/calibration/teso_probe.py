"""Noncommercial research adapter for TESO by Moravec, Sara & Sugimoto, CVPR 2026.
Reference optimizer and feature extractor from github.com/moravecj/TESO, CC BY-NC 4.0.
Replaces CARLA file loading and FAISS exact search with M3ED rectified stereo and exact dot products.
"""
from pathlib import Path
import numpy as np,sys,json,hashlib,time,yaml,cv2,types
from clearml import Task
import EssentialMatrixManifold as em
sys.modules['include']=types.ModuleType('include')
sys.modules['include.EssentialMatrixManifold']=em
from SGDSchaulEssentialManifold import SGDSchaulEssentialManifold
from FeatureExtraction import FeatureExtractor
cv2.setNumThreads(1)
def run(ds):
 p=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel') if ds=='m3ed' else Path.cwd().parent/('m3ed-'+ds)/'images'
 meta=yaml.safe_load((p/'intrinsics.yaml').read_text())
 K=np.array([[meta['fx'],0,meta['cx']],[0,meta['fy'],meta['cy']],[0,0,1.]])
 rows=[s.split(',') for s in (p/'mav0/cam0/data.csv').read_text().splitlines() if s and not s.startswith('#')]
 feature=FeatureExtractor.__new__(FeatureExtractor);feature.sift=cv2.SIFT_create(nfeatures=1000)
 E=np.array([[0,0,0],[0,0,1],[0,-1,0.]])
 u,s,v=np.linalg.svd(E)
 emm=em.EssentialMatrixManifold(.001,u,v)
 optimizer=SGDSchaulEssentialManifold(emm,.00025)
 history=[]
 def matches(a):
  indices=np.argpartition(a,-5,axis=1)[:,-5:]
  score=np.take_along_axis(a,indices,axis=1)
  return np.take_along_axis(indices,np.argsort(-score,axis=1),axis=1)
 delays=[]
 for k,(stamp,file) in enumerate(rows):
  imgs=[cv2.imread(str(p/f'mav0/cam{i}/data'/file),0) for i in (0,1)]
  start=time.perf_counter()
  (x,m),(y,n)=[feature.extract_sift(im) for im in imgs]
  if m is not None and n is not None and min(len(m),len(n))>=5:
   m=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1.e-9)
   n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-9)
   a=m@n.T
   optimizer.update(np.linalg.inv(K)@x,np.linalg.inv(K)@y,matches(a),matches(a.T))
  R1,R2,t=cv2.decomposeEssentialMat(emm._U@emm.E_0@emm._Vh)
  R=R1 if np.trace(R1)>np.trace(R2) else R2
  if t[0,0]>0:t=-t
  delays.append((time.perf_counter()-start)*1000)
  history.append([k,int(stamp),*R.flatten(),*t.flatten()])
  if k%250==0:print(ds,k,history[-1][4]*K[0,0],flush=True)
 a=np.array(history)
 np.savez_compressed(ds+'.npz',history=a,K=K,ms=delays)
 return dict(n=len(a),cpu_ms=float(np.median(delays)),center_px=float(np.median(a[:,4]*K[0,0])))
if __name__=='__main__':
 t=Task.init(project_name='vio-bench/twig-calibration-20261216',task_name=Path.cwd().name,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
 try:
  t.set_parameters({'datasets':sys.argv[1:],'reference':'https://github.com/moravecj/TESO','sigm':.001,'k':5,'sha':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path.cwd().glob('*.py')}})
  result={ds:run(ds) for ds in sys.argv[1:]}
  result['task']=t.id
  Path('summary.json').write_text(json.dumps(result))
  t.upload_artifact('summary',result,wait_on_upload=True)
 finally:t.close()
