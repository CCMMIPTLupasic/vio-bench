from holdout import *
from inputs import NEW
from external.registered_depth import inverse_depth_prior
from concurrent.futures import ProcessPoolExecutor
def process(n):
    if Path('strict/'+n+'.npz').exists():return
    a=obs(n);root=P/'external/frames' if n in NEW else P.parent/'twig-scale-night-20261221/frames'
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    rows=a['rows'];start=np.repeat(np.arange(len(a['cut']))*2,np.diff(np.r_[0,a['cut']]))
    origin=start+rows[:,0].astype(int)
    idx=origin.argsort();fb=float(a['fb']);out=np.empty((len(rows),2),'float32');stats=[]
    y=np.arange(-20,21);x=np.floor(np.sqrt(400-y*y)).astype(int)
    for ids in np.split(idx,np.flatnonzero(np.diff(origin[idx]))+1):
        k=origin[ids[0]]
        L,R=[cv2.imread(str(root/n/f'{k:05d}-{i}.png'),0)for i in [0,1]]
        d=engine.compute(L,R).astype('float32')/16.
        z=np.divide(fb,d,out=np.full_like(d,np.nan),where=d>.5)
        _,prec=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        ok=prec>0
        pts=np.rint(rows[ids,2:4]).astype(int);u,v=pts.T
        np.testing.assert_allclose(d[v,u]+1.5,rows[ids,6]*fb,atol=.0001)
        assert ok[v,u].all(),(n,k,ok[v,u].mean())
        if k%16==0:
            corners=cv2.goodFeaturesToTrack(L,700,.005,10,blockSize=5)
            if corners is not None:
                cx,cy=corners[:,0].astype(int).T
                inside=(cx>=21)&(cy>=21)&(cx<L.shape[1]-21)&(cy<L.shape[0]-21)
                for label,m in [('valid',d>.5),('range',d>2),('stable',ok)]:
                    keep=m[cy,cx]&inside
                    if keep.sum()<8:continue
                    a0,b0=cx[keep],cy[keep]
                    def avg(mask):
                        r,c=np.mgrid[-20:21,-20:21].reshape(2,-1);sel=r*r+c*c<=400
                        val=np.where(mask,d,np.nan)[b0[:,None]+r[sel],a0[:,None]+c[sel]]
                        return np.nanmean(val,axis=1)
                    diff=d[b0,a0]-avg(d>.5)
                    stats.append(dict(route=n,frame=k,kind=label,N=len(diff),share=np.mean(diff>0),median=np.median(diff)))
        vi=v[:,None]+y;good=(vi>=0)&(vi<d.shape[0]);vi=vi.clip(0,d.shape[0]-1)
        left=(u[:,None]-x).clip(0,d.shape[1]);right=(u[:,None]+x+1).clip(0,d.shape[1])
        def sumdisk(field):
            c=cv2.integral(field,sdepth=cv2.CV_32S)
            # Derive row-wise cumulative sum from integral image
            c=np.diff(c,axis=0)
            return ((c[vi,right]-c[vi,left])*good).sum(axis=1)
        for j,mask in enumerate((d>2,ok)):
            count=sumdisk(mask.astype('uint8'))
            total=sumdisk(np.where(mask,d*16,0).astype('uint8')) if d.max()<16 else np.diff(cv2.integral(np.where(mask,d*16,0).astype('float32'),sdepth=cv2.CV_64F),axis=0)
            if total.ndim==2:total=((total[vi,right]-total[vi,left])*good).sum(1)
            assert (count>0).all()
            out[ids,j]=total/count/16+1.5
    np.savez_compressed('strict/'+n+'.npz',disparity=out)
    if stats:save('strict/'+n,stats)
    print(n,len(out),flush=True)
if __name__=='__main__':
    Path('strict').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2)as pool:list(pool.map(process,GT+TEST))
