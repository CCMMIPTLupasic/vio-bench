"""Regular sampling of rectified pixels, fresh corners and tracks, same frames & masks."""
from holdout import *
from inputs import NEW
def compare(n):
    a=obs(n);root=P/'external/frames' if n in NEW else P.parent/'twig-scale-night-20261221/frames'
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    Y,X=np.mgrid[-20:21,-20:21];kernel=(Y*Y+X*X<=400).astype(np.float32)
    rows=a['rows'];start=np.repeat(np.arange(len(a['cut']))*2,np.diff(np.r_[0,a['cut']]))
    origin=start+rows[:,0].astype(int)
    out=[];rng=np.random.default_rng(42)
    for k in range(0,len(a['t']),16):
        L,R=[cv2.imread(str(root/n/f'{k:05d}-{i}.png'),0)for i in [0,1]]
        d=engine.compute(L,R).astype('float32')/16.
        good=d>.5;d+=1.5
        def sm(m):return cv2.filter2D(m,-1,kernel,borderType=cv2.BORDER_CONSTANT)
        avg=sm(d*good)/np.maximum(1,sm(good.astype('float32')))
        good[:21]=False;good[-21:]=False;good[:,:21]=False;good[:,-21:]=False
        valid=np.flatnonzero(good)
        if not len(valid):continue
        corners=cv2.goodFeaturesToTrack(L,700,.005,10,blockSize=5)
        if corners is None:continue
        pts=np.unique(rows[origin==k,2:4].astype(int),axis=0)
        idx=rng.choice(valid,size=min(5000,len(valid)),replace=False)
        groups=[np.column_stack(np.unravel_index(idx,L.shape))[:,::-1],corners[:,0].astype(int),pts]
        for tag,(u,v) in zip(('random','corners','tracks'),[x.T for x in groups]):
            q=good[v,u];u=u[q];v=v[q]
            if len(u)<8:continue
            log=np.log(avg[v,u]/d[v,u]);delta=d[v,u]-avg[v,u]
            out.append(dict(route=n,frame=k,kind=tag,N=len(u),share=(log<0).mean(),median=np.median(delta),mean=delta.mean(),log=np.median(log)))
    return out
if __name__=='__main__':
    rows=[]
    for n in GT+TEST:
        x=compare(n);rows+=x;print(n,len(x),flush=True)
    save('corners',rows)
