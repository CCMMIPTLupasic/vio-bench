from extract import *
from depth_model import data
def verify(n):
    a=obs(n);K=a['K'];T=a['T'];fb=a['fb'];p,q,good=truth(a,a['t'])
    p=p+q.apply(T[:3,3]);q=q*Rotation.from_matrix(T[:3,:3])
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d=data(n);results=[];table={int(g[0,9])-(34 if n=='m3ed'else 0):g for g in lidar(n)}
    for ix in np.split(np.arange(len(d['x'])),np.flatnonzero(np.diff(d['frame']))+1):
        i=int(d['frame'][ix[0]]);j=i+1
        g=table[i];idx={(int(x),int(y)):v for x,y,_,v in g[:,:4]};xy=np.c_[d['x'][ix],d['y'][ix]]
        raw=np.array([idx[(int(x),int(y))]for x,y in xy])
        pts=(xy-K[:2,2])/K.diagonal()[:2]
        X=np.c_[pts,np.ones(len(xy))]*(fb/raw[:,None].astype(float))
        target=q[j].inv().apply(q[i].apply(X)+p[i]-p[j]);z=target[:,2]
        ref=K[:2,2]+K.diagonal()[:2]*(target[:,:2]/z[:,None])
        np.testing.assert_allclose(z,d['Z'][ix],atol=2.e-5)
        np.testing.assert_allclose(ref,np.c_[d['rx'][ix],d['ry'][ix]],atol=.0002)
        D=engine.compute(im(n,j),im(n,j,1)).astype('float32')/16.
        D[D<=.5]=np.nan;D+=1.5
        u,w=np.rint(np.c_[d['u'][ix],d['v'][ix]]).astype(int).T
        yy,xx=np.mgrid[-20:21,-20:21].reshape(2,-1)
        vals=D[w[:,None]+yy,u[:,None]+xx]
        block=[]
        for r in (2,5,10,20):
            val=vals[:,(xx*xx+yy*yy<=r*r)];s=np.nansum(val,axis=1);cnt=np.isfinite(val).sum(1)
            block.append(s/np.where(cnt>0,cnt,np.nan))
        results.append(np.column_stack(block))
    r=np.vstack(results)
    np.testing.assert_allclose(r[:,1],d['avg5'],atol=1.e-4)
    np.save('depth/'+n+'-means.npy',r.astype('float32'))
    print(n,len(r),flush=True)
if __name__=='__main__':
    for n in cars:verify(n)
