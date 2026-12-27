from fusion_run import *
from inputs import track
from translation import initialize
from functools import lru_cache
import cv2
TEST=['long','penno','penno_night','ritten','hall_day','hall_night']
def extract(n):
    a=obs(n);t=a['t'];s=a['stamps'];w=a['rates']
    trace=delay(t,s,w,np.load(P/f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    st,w,acc=retime(t,s,w,a['acc'],trace)
    rows=a['rows'].astype(float);blocks=np.split(rows,a['cut'][:-1])
    init,ok=initialize(dict(a,stamps=st,rates=w,acc=acc),blocks)
    root=P.parent/'twig-scale-night-20261221/frames'/n
    @lru_cache(maxsize=10)
    def frame(i,c=0):
        v=cv2.imread(str(root/f'{i:05d}-{c}.png'),0);assert v is not None
        return v
    course=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING).course
    corr=np.full((len(t),3),np.nan)
    fn=motion_bias.image_correction
    def capture(i,j,K,g,v):
        assert j==i+2
        value=fn(frame(i),frame(j),K,g,v)
        if value is not None:corr[i]=value
        return value
    with patch.object(motion_bias,'image_correction',capture):
        for i,z in enumerate(init):course.advance(z,z,i)
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    Y,X=np.mgrid[-20:21,-20:21];kernel=(Y*Y+X*X<=400).astype(np.float32)
    y,x=np.mgrid[-5:6,-5:6].reshape(2,-1);sel=(x*x+y*y<=25);x,y=x[sel],y[sel]
    meta=np.full((len(rows),6),np.nan)
    steps=np.repeat(np.arange(len(blocks))*2,[len(block) for block in blocks])
    src=steps+rows[:,0].astype(int);dst=steps+rows[:,1].astype(int)
    idx=np.argsort(src)
    for ids in np.split(idx,np.where(np.diff(src[idx]))[0]+1):
        i=src[ids[0]]
        for j in np.unique(dst[ids]):
            ix=ids[dst[ids]==j];u=rows[ix,2:4]
            v,b,h,valid=track(frame(i),frame(j),u)
            assert valid.all() and np.max(np.linalg.norm(v-rows[ix,4:6],axis=1))<.01
            meta[ix,:2]=np.c_[b,h]
        d=engine.compute(frame(i),frame(i,1)).astype('float32')/16.
        u,v=np.rint(rows[ids,2:4]).astype(int).T
        np.testing.assert_allclose(d[v,u]+1.5,rows[ids,6]*a['fb'],atol=.0001)
        d[d<=.5]=np.nan;d+=1.5
        val=d[v[:,None]+y,u[:,None]+x]
        low,med,hi=np.nanpercentile(val,[10,50,90],axis=1)
        def sm(m):return cv2.filter2D(m,-1,kernel,borderType=cv2.BORDER_CONSTANT)[v,u]
        avg20=sm(np.nan_to_num(d))/np.maximum(1,sm(np.isfinite(d).astype('float32')))
        meta[ids,2:]=np.column_stack([np.nanmean(val,axis=1),(hi-low)/med,np.isfinite(val).mean(1),avg20])
    assert np.isfinite(meta).all()
    np.savez_compressed('extra/'+n+'.npz',init=init,meta=meta,corr=corr,ok=ok,trace=trace)
    print(n,len(rows),ok.mean(),flush=True)
def cached(n):
    a=obs(n);r=np.load('extra/'+n+'.npz')
    st,w,acc=retime(a['t'],a['stamps'],a['rates'],a['acc'],r['trace'])
    return a,r['init'],st,w,acc,r['corr'],r['meta']
if __name__=='__main__':
    for n in TEST:
        if not Path('extra/'+n+'.npz').exists():extract(n)
        x=cached(n)
        for label in ('base','avg20','joint','joint5','joint20'):
            if not Path('runs/'+n+'-'+label+'.csv').exists():run(n,label,x)
