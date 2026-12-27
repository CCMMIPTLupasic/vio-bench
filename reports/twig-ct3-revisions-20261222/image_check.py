"""Secondary image check. Forward LK from both predictions and reverse LK. No GT."""
from pathlib import Path
import cv2,os
from stats import np,read
def norm(x):return np.linalg.norm(x,axis=1)
def track(img,img2,src,hint):
    out,ok,_=cv2.calcOpticalFlowPyrLK(img,img2,src.astype('f'),hint.astype('f').copy(),winSize=(15,15),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
    return out,ok.ravel()>0
def run(key):
    a=read(key)
    m=a['meta']
    times=np.unique(np.r_[m['source'],m['target']]).astype(int)
    images={k:cv2.imread(str(Path(os.environ['FRAMES'])/'m3ed'/f'{k-34:05d}-0.png'),0) for k in times}
    pairs,ix=np.unique(np.c_[m['source'],m['target']].astype(int),axis=0,return_inverse=True)
    ref=np.full((len(m),2),np.nan)
    for k,(i,j) in enumerate(pairs):
        q=np.flatnonzero((ix.ravel()==k)&(a['count']>=2))
        if not len(q):continue
        src=a['src'][q]
        b1,s1=track(images[i],images[j],src,a['coords'][q,0])
        b2,s2=track(images[i],images[j],src,a['coords'][q,a['count'][q]-1])
        mid=(b1+b2)/2
        back,s3=track(images[j],images[i],mid,src)
        ok=s1&s2&s3&(norm(b1-b2)<.25)&(norm(back-src)<.5)
        ref[q[ok]]=mid[ok]
    np.save('inputs/'+key+'-lk',ref)
    print(key,np.isfinite(ref[:,0]).sum())
if __name__=='__main__':
    cv2.setNumThreads(1)
    for key in ['pathA','pathB']:run(key)
