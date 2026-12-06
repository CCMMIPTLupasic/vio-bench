"""KLT on every prepared input frame, with the same FB gate as native M3ED."""
from collections import OrderedDict
import cv2
import numpy as np
from native_lk import NativeLK

class GraphLK(NativeLK):
    def __init__(self,stamps):
        self.stamps=np.asarray(stamps,dtype=np.int64)
        if np.any(np.diff(self.stamps)<=0):raise ValueError('Non-monotonic camera timestamps')
        self.indices=np.arange(len(stamps));self.current=-1;self.seeds={}
        self.images={};self.endpoints=OrderedDict()
        self.max_gap_ns=max(60000000,int(1.5*np.median(np.diff(self.stamps))))
        self.stats=dict(agreed=0,disagreed=0,unavailable=0,native_pair_calls=0,max_gap_ns=self.max_gap_ns,input_median_dt_ns=float(np.median(np.diff(self.stamps))))
    def image(self,index):
        if index>self.current:raise ValueError('Future camera access')
        return self.images[index]
    def advance(self,frame,image):
        if frame!=self.current+1:raise ValueError('Camera frames must be continuous')
        if image.ndim==3:image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if image.ndim!=2 or image.dtype!=np.uint8:raise ValueError('LK requires uint8 grayscale camera')
        self.images[frame]=image.copy();self.current=frame
        for old in list(self.images):
            if old<frame-63:del self.images[old]
    def _step(self,previous,current,points):
        result=np.full_like(points,np.nan);live=np.flatnonzero(np.isfinite(points).all(axis=1))
        if not len(live) or abs(self.stamps[current]-self.stamps[previous])>self.max_gap_ns:return result
        src,dst=self.image(previous),self.image(current);p=points[live,None]
        opts=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.005))
        q,ok,_=cv2.calcOpticalFlowPyrLK(src,dst,p,None,**opts)
        if q is None:return result
        ids=np.flatnonzero(ok.ravel().astype(bool)&np.isfinite(q[:,0]).all(axis=1))
        self.stats['native_pair_calls']+=1
        if len(ids):
            q=q[ids];rev,back,_=cv2.calcOpticalFlowPyrLK(dst,src,q,None,**opts)
            if rev is None:return result
            h,w=dst.shape;x,y=q[:,0].T
            good=(back.ravel().astype(bool)&(np.linalg.norm((rev-p[ids])[:,0],axis=1)<.35)&(x>12)&(x<w-13)&(y>12)&(y<h-13))
            result[live[ids[good]]]=q[good,0]
        return result
    def close(self):
        self.images.clear();self.endpoints.clear();self.seeds.clear()

def attach(slam,stamps):
    gate=GraphLK(stamps);original=slam.generate_patches
    def generate(image):
        patches,colors=original(image);middle=patches.shape[-1]//2;frame=int(slam.n)
        gate.register(frame,patches[0,:,:2,middle,middle].detach().cpu().numpy(),slam.frontend_query_valid[frame].detach().cpu().numpy())
        return patches,colors
    slam.generate_patches=generate;slam.lk_tracker=gate
    slam.frontend_stats['graph_lk_counters']=gate.stats
    return gate
