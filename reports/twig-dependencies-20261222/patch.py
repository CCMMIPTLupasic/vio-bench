from base import *
import sys
sys.path.append(os.environ.get('PREV','../twig-residuals-20261222'))
from inputs import obs,P,NEW,GT
import cv2
def compute(n,wide=False):
    a=obs(n);data=a['rows'];hh=np.zeros((len(data),3),np.float32)
    groups=np.split(np.arange(len(data)),a['cut'][:-1])
    base=P/'external/frames' if n in NEW else P.parent/'twig-scale-night-20261221/frames'
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    source=np.empty(len(data),int)
    for k,g in enumerate(groups):source[g]=2*k+data[g,0].astype(int)
    idx=source.argsort()
    yy,xx=np.mgrid[-5:6,-5:6].reshape(2,-1);sel=(xx*xx+yy*yy<=25);xx,yy=xx[sel],yy[sel]
    sizes=[2,5,10,20]
    kernels={}
    if wide:
        hh=np.zeros((len(data),len(sizes)),np.float32)
        for r in sizes:
            Y,X=np.mgrid[-r:r+1,-r:r+1]
            kernels[r]=(X*X+Y*Y<=r*r).astype(np.float32)
    for g in np.split(idx,np.where(np.diff(source[idx]))[0]+1):
        i=source[g[0]]
        d=engine.compute(*[cv2.imread(str(base/n/f'{i:05d}-{k}.png'),0) for k in [0,1]]).astype('float32')/16.
        u,v=np.rint(data[g,2:4]).astype(int).T
        assert np.allclose(d[v,u]+1.5,data[g,6]*a['fb'],atol=.0001)
        d[d<=.5]=np.nan;d+=1.5
        if wide:
            valid=np.isfinite(d).astype(np.float32)
            sums=np.nan_to_num(d)
            for k,r in enumerate(sizes):
                def sm(a):return cv2.filter2D(a,-1,kernels[r],borderType=cv2.BORDER_CONSTANT)[v,u]
                hh[g,k]=sm(sums)/np.maximum(1,sm(valid))
            continue
        val=d[v[:,None]+yy,u[:,None]+xx]
        mask=np.isfinite(val)
        s=np.sort(val,axis=1);nt=mask.sum(1)
        def quant(q):
            t=(nt-1)*q;b=t.astype(int);r=t-b
            return s[np.arange(len(t)),b]*(1-r)+s[np.arange(len(t)),np.ceil(t).astype(int)]*r
        hh[g]=np.column_stack([np.nanmean(val,axis=1),(quant(.9)-quant(.1))/quant(.5),mask.mean(1)])
    assert np.isfinite(hh).all()
    if wide:
        np.savez_compressed('apecache/'+n+'-wide.npz',extra=hh)
    else:np.savez_compressed('apecache/'+n+'.npz',extra=hh)
    print(n,len(hh),flush=True)
if __name__=='__main__':
    for n in GT:
        wide='--wide'in sys.argv
        if not Path('apecache/'+n+('-wide' if wide else '')+'.npz').exists():compute(n,wide)
