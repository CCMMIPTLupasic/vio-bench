"""One detector pass per birth frame and one KLT tracker for all points. CPU."""
import os,sys,cv2,torch,numpy as np,time
from pathlib import Path
from scipy.spatial import cKDTree
from gate import CycleGate
from points import balanced_points
sys.path.insert(0,os.environ['LAST'])
from vendor.demo_superpoint import SuperPointFrontend
cv2.setNumThreads(1)
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
det=SuperPointFrontend(os.environ['LAST']+'/vendor/superpoint_v1.pth',4,.015,.7,cuda=False)
@torch.inference_mode()
def extract(n,start,num):
    root=Path(os.environ['FRAMES'])/n
    imu=np.load(root/'imu.npz')
    gtpath=root/'reference.npz' if (root/'reference.npz').exists()else Path(os.environ['RAW']).parent/'twig-parallax-20261221/inputs'/(n+'-ref.npz')
    g=np.load(gtpath)['gt']
    ts=imu['clock'][start:start+num]
    sel=(imu['stamps']>=ts[0]-.2)&(imu['stamps']<=ts[-1]+.2)
    a=dict(time=ts,K=imu['K'],T=imu['T'],stamps=imu['stamps'][sel],rates=imu['rates'][sel],fxB=imu['fb'],
           gt=g[(g[:,0]>=ts[0]-.3)&(g[:,0]<=ts[-1]+.3)],offset=0 if n.startswith('spot')else 1.5)
    def read(t,c):return cv2.imread(str(root/f'{start+t:05d}-{c}.png'),0)
    stereo=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    gate=CycleGate(window=10)
    points=[];obs=[];timing=[];count=0
    for t in range(num):
        im=read(t,0)
        xy=np.empty((0,2))
        if t%2==0:
            allp=det.run(im.astype('f')/255.)[0].T
            seed,valid,_=balanced_points(allp,100,640,400)
            seed=seed[valid]
            xy=allp[:,:2]
            extra=xy[(xy>=10).all(1)&(xy<[630,390]).all(1)]
            d=cKDTree(seed).query(extra)[0]
            xy=np.vstack([seed,extra[(d>0)&(d<=60)]])
            assert len(np.unique(xy,axis=0))==len(xy)
            u,v=xy.astype(int).T
            z=stereo.compute(im,read(t,1))[v,u]/16.
            rho=np.where(z>.5,(z+a['offset'])/a['fxB'],0)
            points.append(np.c_[np.full(len(xy),t),xy,rho,np.arange(len(xy))<len(seed)])
        tic=time.perf_counter()
        ids,y,e=gate.advance(t,im,np.arange(count,count+len(xy)),xy)
        timing.append(1000*(time.perf_counter()-tic))
        count+=len(xy)
        good=e<.5
        obs.append(np.c_[ids[good],np.full(good.sum(),t),y[good],e[good]])
        keep=gate.err<.5
        for key in ('err','ids','birth','xy'):setattr(gate,key,getattr(gate,key)[keep])
    pt=np.vstack(points);o=np.vstack(obs)
    print(n,len(pt),len(o),int(pt[o[:,0].astype(int),4].sum()),np.median(timing),flush=True)
    np.savez_compressed('inputs/'+n,points=pt,obs=o,timing=timing,**{k:a[k]for k in ('K','T','gt','stamps','rates','time','offset','fxB')})
if __name__=='__main__':
    for s in Path('clips.txt').read_text().split():
        n,start,num=s.split(':')
        if not Path('inputs/'+n+'.npz').exists():extract(n,int(start),int(num))
