"""Incremental, independent KLT validation. One stream per camera."""
import cv2
import numpy as np

class CycleGate:
    def __init__(self,window=10,border=9):
        if window<2 or border<0:raise ValueError('invalid window or border')
        self.window=window;self.border=border
        self.last=None;self.prev=None
        self.ids=np.empty(0,np.int64);self.birth=self.ids.copy()
        self.xy=np.empty((0,2),np.float32)
        self.err=np.empty(0,np.float32)
    @staticmethod
    def _lk(a,b,q):
        r,status,_=cv2.calcOpticalFlowPyrLK(a,b,q,None,winSize=(17,17),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
        return r,status.ravel().astype(bool)
    def advance(self,frame,image,ids=(),xy=()):
        """Process one real frame and its newly born queries. Missing outputs mean failure."""
        if self.last is not None and frame!=self.last+1:raise ValueError('nonconsecutive frames')
        if image.ndim!=2 or image.dtype!=np.uint8:raise ValueError('single channel uint8 input required')
        if self.prev is not None and self.prev.shape!=image.shape:raise ValueError('image shape changed')
        ids=np.asarray(ids,dtype=np.int64).ravel()
        xy=np.asarray(xy,dtype=np.float32).reshape(-1,2)
        if len(xy)!=len(ids) or not np.isfinite(xy).all() or len(np.unique(ids))!=len(ids) or np.intersect1d(self.ids,ids).size:
            raise ValueError('bad query shape or duplicated track ID')
        active=frame-self.birth<self.window
        old=self.xy[active]
        if len(old):
            nxt,ok=self._lk(self.prev,image,old)
            back,rev=self._lk(image,self.prev,nxt)
            limit=np.array(image.shape[::-1])-self.border
            ok&=rev&(nxt>=self.border).all(1)&(nxt<limit).all(1)&np.isfinite(back).all(1)
            err=np.maximum(self.err[active],np.linalg.norm(back-old,axis=1))
            old=nxt[ok];err=err[ok]
            active[active]=ok
        else:err=np.empty(0,np.float32)
        surviving=self.ids[active]
        self.birth=np.r_[self.birth[active],np.full(len(ids),frame,dtype=np.int64)]
        self.ids=np.r_[surviving,ids]
        self.xy=np.vstack([old,xy])
        self.err=np.r_[err,np.zeros(len(ids),np.float32)]
        self.last=frame;self.prev=image.copy()
        return surviving,old,err

def preserve_links(source,target,valid,passed,min_count=3):
    """Keep accepted edges, then rescue only necessary edges in time order.
    Works on an available batch, with no future edges needed for a decision.
    """
    s=np.asarray(source,int);t=np.asarray(target,int)
    valid=np.asarray(valid,bool);accept=valid&np.asarray(passed,bool)
    if np.any(t<=s) or np.any(s<0):raise ValueError('forward edges required')
    if not len(s):return accept
    pairs,ix=np.unique(np.c_[t,s],axis=0,return_inverse=True)
    ix=ix.ravel()
    original=np.bincount(ix[valid],minlength=len(pairs))
    filtered=np.bincount(ix[accept],minlength=len(pairs))
    parent=np.arange(t.max()+1)
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    restore=np.zeros(len(pairs),bool)
    # Within one target frame connect all surviving pairs first.
    for q in np.lexsort((-original,-filtered,(filtered<min_count).astype(int),pairs[:,0])):
        if original[q]<min_count:continue
        j,i=pairs[q];u,v=root(i),root(j)
        if u!=v:
            if filtered[q]<min_count:restore[q]=True
            parent[u]=v
    return accept|(valid&restore[ix])
