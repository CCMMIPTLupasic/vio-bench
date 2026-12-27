"""Re-track only pixels with nearby LiDAR support. Requires archived M3ED imagery."""
import numpy as np,zipfile,glob,io,cv2
from pathlib import Path
from functools import lru_cache
cv2.setNumThreads(1)
root=Path('../twig-scale-night-20261221/frames')
@lru_cache(maxsize=6)
def im(n,j,cam=0):
    v=cv2.imread(str(root/n/f'{j:05}-{cam}.png'),0)
    assert v is not None
    return v
sg=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
def raw(n):
    name='Tree' if n=='m3ed' else n.title()
    ar=zipfile.ZipFile(glob.glob('../vio-track-influence*/paired/conditional/calibration/depth'+name+'.zip')[0])
    x=np.load(io.BytesIO(ar.read(next(k for k in ar.namelist() if k.endswith('samples.npz')))))['a']
    return np.split(x,np.where(np.diff(x[:,9]))[0]+1)
def match(n,k,packet):
    d=sg.compute(im(n,k),im(n,k,1))/16
    return np.mean(d[packet[:,1].astype(int),packet[:,0].astype(int)]==packet[:,2])
def track(n,k,j,points):
    opts=dict(winSize=(17,17),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
              criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    u=np.ascontiguousarray(points[:,:2],dtype=np.float32).reshape(-1,1,2)
    v,ok,_=cv2.calcOpticalFlowPyrLK(im(n,k),im(n,j),u,u.copy(),**opts)
    rev,valid,_=cv2.calcOpticalFlowPyrLK(im(n,j),im(n,k),v,u.copy(),**opts)
    xy=v[:,0].astype(float)
    good=(ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(rev[:,0]-u[:,0],axis=1)<.5)
    good&=(xy>=13).all(1)&(xy<[627,387]).all(1)
    return np.c_[np.full(len(xy),k),np.full(len(xy),j),points[:,:2],xy,points[:,2]+1.5,points[:,3],points[:,10]][good]
def collect(n,offset):
    rows=[];ratios=[]
    size=len(np.load('data/'+n+'.npz')['poses'])
    for x in raw(n):
        k=int(x[0,9])-offset
        if not (1<=k<size-1):continue
        ratios.append(match(n,k,x))
        ok=(x[:,4]>=5)&(x[:,5]<1.1)&(x[:,:2]>=14).all(1)&(x[:,:2]<[626,386]).all(1)
        if ok.sum()>=20:
            for j in (k-1,k+1):rows.append(track(n,k,j,x[ok]))
    print(n,len(ratios),np.min(ratios),np.median(ratios),len(rows),flush=True)
    assert min(ratios)>.98
    np.savez_compressed('inputs/'+n+'-lidar.npz',rows=np.vstack(rows),check=ratios)
if __name__=='__main__':
    for n in ('sand','ponds','m3ed','city'):collect(n,34 if n=='m3ed' else 0)
