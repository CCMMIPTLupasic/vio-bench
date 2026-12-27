"""Generate new, overlapping 10-frame predictions for a fixed set of recordings."""
import sys,os,time,types,glob,hashlib
from pathlib import Path
import numpy as np,cv2,torch
sys.path.insert(0,glob.glob("vendor/co-tracker-*")[0])
from cotracker.predictor import CoTrackerPredictor
from vendor.demo_superpoint import SuperPointFrontend
from points import balanced_points
from online_tracker import install
from types import SimpleNamespace
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)
FR=Path(os.environ['FRAMES'])
def points(img,det):
    pts,_,_=det.run(img.astype(np.float32)/255.)
    xy,ok,_=balanced_points(pts.T,100,640,400)
    return xy[ok]
def img(n,k,c=0):
    v=cv2.imread(str(FR/n/f'{k:05d}-{c}.png'),0)
    assert v.shape==(400,640)
    return v
def check(det):
    x=np.load(os.environ['CACHE']+'/frame_000251.npz')['queries'][0]
    for s in range(0,10,2):
        a=points(img('m3ed',250-11-34+s),det)
        b=x[x[:,0]==s,1:]
        print('detector',s,len(a),len(set(map(tuple,a))&set(map(tuple,b))),np.all(a==b))
@torch.inference_mode()
def run(names):
    det=SuperPointFrontend('vendor/superpoint_v1.pth',4,.015,.7,cuda=False)
    if os.environ.get('CACHE'):check(det)
    net=CoTrackerPredictor(checkpoint='vendor/scaled_offline.pth',offline=True,v2=False).eval()
    enc=install(SimpleNamespace(network=net,kf_stride=2,cfg=SimpleNamespace(slam=SimpleNamespace())),iterations=4,backward=False)
    for name in names:
        n,start,num=name.split(':');start=int(start);num=int(num)
        assert num>=10 and num%2==0
        out=Path('runs')/(n+'-'+str(start));out.mkdir(parents=True,exist_ok=True)
        a=np.stack([img(n,k) for k in range(start,start+num)])
        q={s:points(a[s],det)for s in range(0,num,2)}
        print(name,'N',min(map(len,q.values())),max(map(len,q.values())),flush=True)
        for k in range(0,num-9,2):
            file=out/f'{k:04d}.npz'
            if file.is_file():continue
            begin=time.monotonic()
            xy=np.vstack([np.c_[np.full(len(q[k+j]),j),q[k+j]] for j in range(0,10,2)]).astype('f')
            if not len(xy):raise ValueError('no points')
            video=torch.from_numpy(a[k:k+10]).float()[None,:,None].expand(1,-1,3,-1,-1)
            track,vis=net(video=video,queries=torch.from_numpy(xy.copy())[None],backward_tracking=False)
            np.savez_compressed(file,queries=xy,tracks=track[0].numpy(),vis=vis[0].numpy())
            print(n,start,k,round(time.monotonic()-begin,3),float(vis.float().mean()),flush=True)
if __name__=='__main__':run(sys.argv[1:])
