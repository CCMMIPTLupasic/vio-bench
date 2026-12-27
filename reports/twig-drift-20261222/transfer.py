from build import *
def detect(n,z):
    d=dict(np.load('inputs/'+n+'.npz'));s=cv2.SIFT_create(nfeatures=1200)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    feats=[];rows=[];stats=[]
    for j,k in enumerate(d['idx']):
        img=cv2.imdecode(np.frombuffer(z.read(str(k)+'.jpg'),np.uint8),0)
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
    np.savez_compressed('pairs/'+n+'.npz',matches=np.array(rows))
    save('pairs/'+n+'.csv',stats);print(n,len(rows),flush=True)
from blend import *
import zipfile
def extract(n):
    w=Replay(n,[421]);p=Path('../vio-3d-20261214')
    z=np.load(p/(n+'.npz'));cam=np.load(p/(n+'_cam.npz'))
    np.testing.assert_array_equal(w.K,cam['K']);np.testing.assert_array_equal(w.T,cam['T'])
    ids=z['ids'];m=ids<len(w.b)
    np.testing.assert_array_equal(ids[m],np.arange(0,len(w.b),8))
    np.testing.assert_allclose(z['ns'][m]*1.e-9,w.b[ids[m],0],atol=5.e-7,rtol=0.)
    np.savez_compressed('inputs/'+n+'.npz',idx=ids[m],ns=z['ns'][m],K=w.K,T=w.T)
    with zipfile.ZipFile(p/(n+'_images.zip'))as f:detect(n,f)
def check(n):
    w=Replay(n);w.evaluate('base')
    rows=inputs(n,w.ref,w.b,w.K,w.T,w.raw)
    save('signals/'+n+'.csv',rows)
    fits=json.load(open('fit.json'))
    for tag in ['far','all']:
        for model in ['gyro','mixture','student']:
            delta=np.array([change(r,tag,fits[tag],model)for r in rows])
            print(n,tag,model,len(delta),np.count_nonzero(delta),delta.sum(),flush=True)
            w.evaluate(modelname(tag,model),spin(w.b,rows,delta))
            save('trace/'+n+'-transfer.csv',w.results)
    return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:
        if '--images' in sys.argv:list(pool.map(extract,ALL[4:]))
        save('transfer.csv',sum(pool.map(check,ALL[4:]),[]))
