"""Forward/backward image tracking from source alone. No CT3 hints, depth, or pose."""
import cv2,numpy as np,os
from stats import read
cv2.setNumThreads(1)
def norm(x):return np.linalg.norm(x,axis=1)
def track(img,img2,src):
    return cv2.calcOpticalFlowPyrLK(img,img2,src.astype('f'),None,winSize=(17,17),maxLevel=3,criteria=(3,30,.01))
def contrast(a,b,x,y):
    # Per-patch zero-mean normalized correlation
    def patch(im,u):
        grid=np.mgrid[-5:6,-5:6][::-1].reshape(2,-1).T
        p=cv2.remap(im,(u[:,None]+grid).astype('f'),None,cv2.INTER_LINEAR).astype(float)
        return p-p.mean(1,keepdims=True)
    l,r=patch(a,x),patch(b,y)
    return (l*r).sum(1)/np.maximum(1.e-6,norm(l)*norm(r))
def run(key):
    a=read(key);m=a['meta']
    times=np.unique(np.r_[m['source'],m['target']]).astype(int)
    images={k:cv2.imread(os.environ['FRAMES']+'/m3ed/%05d-0.png'%(k-34),0)for k in range(min(times),max(times)+1)}
    ref=np.full((len(m),2),np.nan);score=np.zeros(len(m));err=np.zeros(len(m))
    masks=np.zeros((len(m),4),bool)
    for s in np.unique(m['source']).astype(int):
        ids=np.flatnonzero(m['source']==s)
        points,idx,inverse=np.unique(m['point_id'][ids],return_index=True,return_inverse=True)
        inverse=inverse.ravel()
        xy=a['src'][ids[idx]].astype('f')
        np.testing.assert_array_equal(xy[inverse],a['src'][ids])
        forward=np.ones(len(xy),bool);cycle=forward.copy()
        quality=np.ones(len(xy));fb=np.zeros(len(xy))
        for t in range(s+1,int(m['target'][ids].max())+1):
            u,v=images[t-1],images[t]
            nxt,ok,_=track(u,v,xy)
            back,ok2,_=track(v,u,nxt)
            fb=np.maximum(fb,norm(back-xy))
            quality=np.minimum(quality,contrast(u,v,xy,nxt))
            forward&=(ok.ravel()>0)&(nxt>=9).all(1)&(nxt<[631,391]).all(1)
            cycle&=forward&(ok2.ravel()>0)
            valid=cycle&(fb<.5)
            all_t=m['target'][ids]==t
            masks[ids[all_t]]=np.c_[forward,cycle&(fb<.25),valid,cycle&(fb<1.)][inverse[all_t]]
            use=(m['target'][ids]==t)&valid[inverse]
            k=inverse[use]
            ref[ids[use]]=nxt[k];score[ids[use]]=quality[k];err[ids[use]]=fb[k]
            xy=nxt
    print(key,len(m),np.isfinite(ref[:,0]).sum(),(score>.9).sum(),flush=True)
    np.save("inputs/"+key+"-masks",masks)
    np.savez_compressed('inputs/'+key+'-independent',xy=ref,quality=score,fb=err)
if __name__=='__main__':
    for key in ['pathA','pathB']:run(key)
