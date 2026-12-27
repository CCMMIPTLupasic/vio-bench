from build import *
def detect(job):
    n,phase=job
    d=dict(idx=np.arange(phase,len(np.load('inputs/'+n+'-base.npy')),8));s=cv2.SIFT_create(nfeatures=1200)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    feats=[];rows=[];stats=[]
    for j,k in enumerate(d['idx']):
        img=cv2.imread(str(ROOT/n/f'{k:05d}-0.png'),0)
        t=time.perf_counter()
        kp,desc=s.detectAndCompute(img,None)
        xy=np.array([p.pt for p in kp],float)
        desc=np.sqrt(desc/np.maximum(np.sum(desc,axis=1,keepdims=True),1))
        dt=time.perf_counter()-t
        for gap in (1,):
            if j<gap:continue
            x,a=feats[-gap];t=time.perf_counter()
            out=matcher.knnMatch(a,desc,k=2)
            rev=matcher.match(desc,a)
            ids=[(u.queryIdx,u.trainIdx)for u,v in out if u.distance<.75*v.distance and rev[u.trainIdx].trainIdx==u.queryIdx]
            ms=1e3*(time.perf_counter()-t)
            stats.append(dict(i=j-gap,j=j,total=len(ids),detect=1e3*dt,match=ms))
            rows.extend([[j-gap,j,*x[i],*xy[l]]for i,l in ids])
        feats.append((xy,desc));feats=feats[-1:]
    np.savez_compressed('shift/'+n+str(phase)+'.npz',matches=np.array(rows))
    save('shift/'+n+str(phase)+'.csv',stats);print(n,len(rows),flush=True)
if __name__=='__main__':
    Path('shift').mkdir(exist_ok=True)
    jobs=[(n,i)for i in [4,2,6,1,3,5,7]for n in ('sand','ponds','m3ed','city')]
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(detect,jobs))
