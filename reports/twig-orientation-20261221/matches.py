from build import *
def detect(n):
    d=load(n);s=cv2.SIFT_create(nfeatures=1200)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    feats=[];rows=[];stats=[]
    for j,k in enumerate(d['idx']):
        img=cv2.imread(str(ROOT/n/f'{k:05d}-0.png'),0)
        t=time.perf_counter()
        kp,desc=s.detectAndCompute(img,None)
        xy=np.array([p.pt for p in kp],float)
        desc=np.sqrt(desc/np.maximum(np.sum(desc,axis=1,keepdims=True),1))
        dt=time.perf_counter()-t
        for gap in (1,3,5,10):
            if j<gap:continue
            x,a=feats[-gap];t=time.perf_counter()
            out=matcher.knnMatch(a,desc,k=2)
            rev=matcher.match(desc,a)
            ids=[(u.queryIdx,u.trainIdx)for u,v in out if u.distance<.75*v.distance and rev[u.trainIdx].trainIdx==u.queryIdx]
            ms=1e3*(time.perf_counter()-t)
            stats.append(dict(i=j-gap,j=j,total=len(ids),detect=1e3*dt,match=ms))
            rows.extend([[j-gap,j,*x[i],*xy[l]]for i,l in ids])
        feats.append((xy,desc));feats=feats[-10:]
    np.savez_compressed('pairs/'+n+'.npz',matches=np.array(rows))
    save('pairs/'+n+'.csv',stats);print(n,len(rows),flush=True)
if __name__=='__main__':
    Path('pairs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(detect,ROUTES))
