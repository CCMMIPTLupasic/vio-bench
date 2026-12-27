import os,sys,io,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
import cv2
cv2.setNumThreads(1)
P=Path(os.environ.get('TWIG_FACTORS','../twig-factors-20261222')).resolve()
sys.path.insert(1,str(P))
from signals import data,ALL,FOUR,SPOT,Replay
from clock_model import prefix,at,retime
from contextlib import redirect_stdout,contextmanager
@contextmanager
def cwd(p):
    old=Path.cwd()
    try:os.chdir(p);yield
    finally:os.chdir(old)
NEW=['easy2','road1','plaza']
GT=FOUR+SPOT+NEW
NAMES=dict(zip(ALL+SPOT+NEW,['Tree Tunnel','Ponds Short','Sand 1','UCity','FoMo лето','FoMo зима','Rosario 03','Spot Easy 1','Spot Hard','Spot Easy 2','Spot Road 1','Spot Penno']))
def obs(n):
    if n in NEW:return dict(np.load(P/f'held/{n}-data.npz'),gt=np.load(P/f'external/frames/{n}/reference.npz')['gt'])
    return data(n)
def frame(n,i):
    base=P/'external/frames' if n in NEW else P.parent/'twig-scale-night-20261221/frames'
    fn=base/n/f'{i:05d}-0.png';y=cv2.imread(str(fn),0)
    if y is None:raise FileNotFoundError(fn)
    return y
def save(f,r):
    with open(f,'w')as stream:
        w=csv.DictWriter(stream,r[0]);w.writeheader();w.writerows(r)
def read(f):
    with open(f)as stream:return list(csv.DictReader(stream))
def track(a,b,u):
    options=dict(winSize=(17,17),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    u=np.ascontiguousarray(u,dtype=np.float32).reshape(-1,1,2)
    v,k,e=cv2.calcOpticalFlowPyrLK(a,b,u,u.copy(),**options)
    back,h,_=cv2.calcOpticalFlowPyrLK(b,a,v,u.copy(),**options)
    return v[:,0],np.linalg.norm(back[:,0]-u[:,0],axis=1),e[:,0],k[:,0].astype(bool)&h[:,0].astype(bool)
def truth(a,t):
    g=a['gt'];q=Slerp(g[:,0],R.from_quat(g[:,4:]))(t.clip(g[0,0],g[-1,0]))
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])
    return p,q,(t>=g[0,0])&(t<=g[-1,0])
def norm(x):return np.linalg.norm(x,axis=-1)
def dot(a,b):return np.sum(a*b,axis=-1)
