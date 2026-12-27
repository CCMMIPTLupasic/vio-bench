"""Reproject M3ED sparse LiDAR into next camera. No label used to track or aggregate stereo."""
from base import *
import sys
sys.path.append(os.environ.get('PREV','../twig-residuals-20261222'))
from inputs import obs,truth,track
from scipy.spatial.transform import Rotation
import cv2,zipfile,io,glob,warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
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
def run(n):
    A=obs(n);K=A['K'];T=A['T'];fb=A['fb'];p,q,good=truth(A,A['t'])
    p=p+q.apply(T[:3,3]);q=q*Rotation.from_matrix(T[:3,:3])
    engine=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    h=next(r for r in read('conditional') if r['scene']=='all'and r['model']=='both')
    a,b,c,v=[float(h[k])for k in ('intercept','photo','fb','nu')]
    yy,xx=np.mgrid[-20:21,-20:21].reshape(2,-1);sel=(xx*xx+yy*yy<=400);xx,yy=xx[sel],yy[sel]
    out=[];frames=0
    for g in lidar(n):
        i=int(g[0,9])-(34 if n=='m3ed' else 0);j=i+1
        if not (0<=i and j<len(p)and good[i]and good[j]):continue
        L=im(n,i);R=im(n,i,1);d=engine.compute(L,R)/16.
        assert (g[:,2]==d[g[:,1].astype(int),g[:,0].astype(int)]).mean()>.98
        g=g[(g[:,4]>=5)&(g[:,5]<1.1)&(g[:,:2]>=14).all(1)&(g[:,:2]<[626,386]).all(1)]
        if not len(g):continue
        M=im(n,j);uv,back,photo,ok=track(L,M,g[:,:2])
        X=np.einsum('ij,kj->ik',np.c_[g[:,:2],np.ones(len(g))],np.linalg.inv(K))*(fb/g[:,3:4])
        target=q[j].inv().apply(q[i].apply(X)+p[i]-p[j]);z=target[:,2]
        ref=np.einsum('ij,kj->ik',target,K)[:,:2]/z[:,None]
        ok&=(back<.5)&(uv>=21).all(1)&(uv<[619,379]).all(1)&(ref>=0).all(1)&(ref<[640,400]).all(1)&(z>1)&(z<40)
        if not ok.any():continue
        uv,back,photo,g,z,ref=[u[ok]for u in (uv,back,photo,g,z,ref)]
        s=np.exp(a+b*np.log1p(photo)+c*np.log1p(100*back))
        risk=(1+1/(v*s*s))**(-v*.5)
        d=engine.compute(M,im(n,j,1)).astype('float32')/16.
        d[d<=.5]=np.nan;d+=1.5
        u,w=np.rint(uv).astype(int).T
        rr=np.rint(ref).astype(int);oracle=d[rr[:,1].clip(0,399),rr[:,0].clip(0,639)]
        row=dict(frame=np.full(len(z),i),dt=g[:,10],x=g[:,0],y=g[:,1],u=uv[:,0],v=uv[:,1],rx=ref[:,0],ry=ref[:,1],Z=z,fb=np.full(len(z),fb),back=back,photo=photo,s=s,risk=risk,center=d[w,u],oracle=oracle)
        for radius in (2,5,10,20):
            use=xx**2+yy**2<=radius**2
            val=d[w[:,None]+yy[use],u[:,None]+xx[use]]
            lo,m,hi=np.nanpercentile(val,[10,50,90],axis=1)
            row['m'+str(radius)]=m
            row['spread'+str(radius)]=(hi-lo)/m
            row['coverage'+str(radius)]=np.isfinite(val).mean(1)
            if radius==5:
                row['avg5']=np.nansum(val,axis=1)/np.maximum(1,np.isfinite(val).sum(1));row['avg5'][~np.isfinite(m)]=np.nan
                r2=(u[:,None]+xx[use]-uv[:,0:1])**2+(w[:,None]+yy[use]-uv[:,1:2])**2
                weight=(1+r2/(v*s[:,None]**2))**(-.5*(v+2))
                weight*=np.isfinite(val)
                row['student']=np.nansum(weight*val,axis=1)/np.maximum(weight.sum(1),1.e-20)
                row['student'][~np.isfinite(m)]=np.nan
        out.append(np.column_stack(list(row.values())).astype(np.float32));frames+=1
    x=np.vstack(out)
    np.savez_compressed('depth/'+n+'.npz',data=x,keys=list(row))
    print(n,frames,len(x),flush=True)
if __name__=='__main__':
    for n in cars:
        if not Path('depth/'+n+'.npz').exists():run(n)
