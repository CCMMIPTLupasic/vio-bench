"""Sparse keyframe landmarks with known depths, independently matched without IMU or KLT."""
from build import *
class Tracker:
    def __init__(self,K):
        self.K=K
        self.extractor=cv2.ORB_create(nfeatures=1200,fastThreshold=12)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    def features(self,img,z):
        kp,d=self.extractor.detectAndCompute(img,None)
        if d is None:return np.empty((0,2),np.float32),np.empty((0,32),np.uint8),np.empty((0,3),np.float32)
        xy=np.array([k.pt for k in kp],np.float32)
        x,y=np.rint(xy).astype(int).T
        depth=z[y,x]
        xyz=np.column_stack(((xy-self.K[:2,2])/self.K.diagonal()[:2],np.ones(len(x))))*depth[:,None]
        return xy,d,xyz.astype(np.float32)
    def estimate(self,a,b):
        idx=np.where(a[2][:,2]>0)[0]
        if len(idx)<12 or len(b[0])<2:return
        matches=self.matcher.knnMatch(a[1][idx],b[1],k=2)
        cand=sorted([(m.distance,int(idx[m.queryIdx]),m.trainIdx) for m,r in matches if m.distance<.75*r.distance])
        keep={}
        for _,i,j in cand:keep.setdefault(j,i)
        if len(keep)<12:return
        X=np.ascontiguousarray(a[2][list(keep.values())],np.float64)
        xy=np.ascontiguousarray(b[0][list(keep)],np.float64)
        ok,r,t,inliers=cv2.solvePnPRansac(X,xy,self.K,None,iterationsCount=120,reprojectionError=3.,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
        if not ok or len(inliers)<10 or len(inliers)<.4*len(X):return
        I=inliers.ravel()
        r,t=cv2.solvePnPRefineLM(X[I],xy[I],self.K,None,r,t)
        A=cv2.Rodrigues(r)[0]
        Z=np.einsum('ij,kj->ik',X[I],A)+t.ravel()
        if np.any(Z[:,2]<=.3)or not np.isfinite(Z).all():return
        err=np.linalg.norm((Z[:,:2]/Z[:,2:])*self.K.diagonal()[:2]+self.K[:2,2]-xy[I],axis=1)
        if np.median(err)>2.:return
        return Rotation.from_matrix(A.T).as_quat(),len(I),len(I)/len(X),np.median(err)
def extract(n):
    d=load(n);tr=Tracker(d['K']);E=stereo()
    out=[];stats=[]
    for i in d['idx']:
        a,b=[cv2.imread(str(ROOT/n/f'{i:05d}-{j}.png'),0) for j in [0,1]]
        depth=stereo_z(E,a,b,d['fb'])
        t=time.perf_counter();feat=tr.features(a,depth);dt=time.perf_counter()-t
        out.append(feat)
        stats.append(dict(route=n,idx=i,features=len(feat[0]),bytes=sum(x.nbytes for x in feat),ms=1e3*dt))
    np.savez_compressed('orb/'+n+'.npz',cuts=np.cumsum([len(x[0])for x in out]),**{str(k):np.concatenate(x) for k,x in enumerate(zip(*out))})
    return stats
def run(n):
    d=load(n);tr=Tracker(d['K']);x=np.load('orb/'+n+'.npz');feat=list(zip(*[np.split(x[str(k)],x['cuts'][:-1])for k in range(3)]))
    rows=[]
    for gap in (1,3,5,10):
        for i in range(2,len(feat)-gap):
            j=i+gap
            t=time.perf_counter()
            est=tr.estimate(feat[i],feat[j]);ms=(time.perf_counter()-t)*1e3
            q,count,frac,cost=est if est is not None else ([np.nan]*4,0,0,np.nan)
            rows.append(dict(route=n,hop=gap,i=i,j=j,size=1,noise=0,count=count,overlap=frac,cost=cost,sd=np.nan,ms=ms,**dict(zip(['qx','qy','qz','qw'],q))))
    save('orb/'+n+'.csv',rows)
if __name__=='__main__':
    Path('orb').mkdir(exist_ok=True)
    import sys
    if '--cached' not in sys.argv:save('orb/build.csv',sum(map(extract,ROUTES),[]))
    for n in ROUTES:run(n)
    from judge import main
    main('orb')
