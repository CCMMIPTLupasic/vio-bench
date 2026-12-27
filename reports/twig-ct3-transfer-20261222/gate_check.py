"""Cross-check batched flow against the original per-track-start implementation."""
import os,cv2,numpy as np
from pathlib import Path
from prepare import gate_sequence
from stats import save
def check(key):
    pre=Path(os.environ['PRE'])/'inputs'
    a=np.load(pre/(key+'.npz'))
    masks=np.load(pre/(key+'-masks.npy'));m=a['meta']
    times=m['source'].astype(int);idx=times.min()
    keys=np.c_[times-idx,m['point_id'].astype(int)%100,m['target'].astype(int)-idx]
    start={}
    for s in np.unique(keys[:,0]):
        ids=keys[:,0]==s
        slots=keys[ids,1]
        q=np.zeros((slots.max()+1,2),np.float32)
        q[slots]=a['src'][ids]
        keep,inverse=np.unique(slots,return_inverse=True);keys[ids,1]=inverse.ravel()
        start[s]=q[keep]
    left=[cv2.imread(os.environ['FRAMES']+'/m3ed/%05d-0.png'%(k-34),0)for k in range(idx,int(m['target'].max())+1)]
    fb,xy,speed=gate_sequence(left,start,keys,12)
    z=np.load(pre/(key+'-independent.npz'))
    compare=np.isfinite(z['xy'][:,0])&np.isfinite(xy[:,0])
    err=np.linalg.norm(z['xy'][compare]-xy[compare],axis=1)
    return dict(path=key,N=len(fb),mask_errors=np.sum((fb<.5)!=masks[:,2]),n_shared=compare.sum(),max_delta=err.max(),median_ms=np.median(speed),p95_ms=np.percentile(speed,95))
if __name__=='__main__':
    rows=list(map(check,['pathA','pathB']))
    print(rows);save('gate_check',rows)
