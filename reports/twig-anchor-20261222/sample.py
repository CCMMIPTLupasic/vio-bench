from holdout import *
import io,glob,zipfile
def lidar(n):
    name='Tree' if n=='m3ed' else n.title()
    path=glob.glob('../vio-track-influence*/paired/conditional/calibration/depth'+name+'.zip')[0]
    with zipfile.ZipFile(path) as ar:
        v=np.load(io.BytesIO(ar.read(next(k for k in ar.namelist() if k.endswith('samples.npz')))))
        x=v['a']
    return np.split(x,np.where(np.diff(x[:,9]))[0]+1)
def im(n,i,c=0):
    a=cv2.imread(f'../twig-scale-night-20261221/frames/{n}/{i:05d}-{c}.png',0)
    assert a is not None
    return a

from external.registered_depth import inverse_depth_prior
from concurrent.futures import ProcessPoolExecutor
def process(n):
    cv2.setNumThreads(1)
    a,*_,meta=load(n);fb=float(a['fb'])
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    rows=a['rows'];origin=np.repeat(np.arange(len(a['cut']))*2,np.diff(np.r_[0,a['cut']]))+rows[:,0].astype(int)
    idx=origin.argsort();by={origin[k[0]]:k for k in np.split(idx,np.flatnonzero(np.diff(origin[idx]))+1)}
    Y,X=np.mgrid[-20:21,-20:21];kernel=(Y*Y+X*X<=400).astype(np.float32)
    result=[]
    for g in lidar(n):
        i=int(g[0,9])-(34 if n=='m3ed' else 0)
        if not 0<=i<len(a['t']):continue
        L=im(n,i);d=engine.compute(L,im(n,i,1)).astype('float32')/16.
        u,v=g[:,:2].astype(int).T
        assert np.mean(d[v,u]==g[:,2])>.98
        z=np.divide(fb,d,out=np.full_like(d,np.nan),where=d>.5)
        _,prec=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        m=d>.5
        def sm(val):return cv2.filter2D(val,-1,kernel,borderType=cv2.BORDER_CONSTANT)
        avg=sm(np.where(m,d+1.5,0))/np.maximum(1,sm(m.astype('float32')))
        flag=np.zeros_like(d)
        if i in by:
            ids=by[i];x,y=np.rint(rows[ids,2:4]).astype(int).T
            np.testing.assert_allclose(avg[y,x],meta[ids,-1],atol=.0002)
            flag[y,x]=1
        result.append(np.c_[np.full(len(u),i),g[:,2:6],g[:,10],prec[v,u]>0,flag[v,u],avg[v,u],u,v].astype('float32'))
    r=np.vstack(result);np.savez_compressed('sparse/'+n+'.npz',data=r)
    print(n,r.shape,r[:,7].sum(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(process,cars))
