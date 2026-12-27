"""Estimate from a newly available CT3 packet then freeze the estimate for the next arrival."""
import numpy as np
from collections import deque
from bias_tracks import ray_fit,relative_rotation,robust

class OffsetTracker:
    def __init__(self,style='reverse',horizon=30,minimum=12):
        self.obs=deque()
        self.style=style
        self.horizon=horizon
        self.minimum=minimum
        self.b=0.
        self.n=0
        self.last=-np.inf
    def add(self,t,pairs,K):
        if not t>self.last:raise ValueError('Non-monotone observation clock')
        self.last=t
        for A,B,q,d,R in pairs:
            pack=ray_fit(A,B,q,d,K,R)
            if pack is None:continue
            val,info=robust(*pack[:3],self.style)
            if np.isfinite(val) and info>0:self.obs.append((t,val))
        while self.obs and self.obs[0][0]<t-self.horizon:self.obs.popleft()
        self.n=len(self.obs)
        if self.n>=self.minimum:
            self.b=float(np.clip(np.median([v for _,v in self.obs]),-1.8,4.))
        return self.b

def attach(cfg,fb,log):
    from tools.native_joint import online_runtime,sparse_frontend
    from pose_pass import reliability
    import torch
    tracker=OffsetTracker(cfg.get('style','reverse'),cfg.get('horizon',30),cfg.get('minimum',12))
    frame=online_runtime.Session.frame
    install=sparse_frontend.install
    cache={}
    session=[]
    def on_frame(self,k):
        image,rho,precision=frame(self,k); timing=self.times[-1]
        if not session:session.append(self)
        cache[k]=rho
        if k>=24:cache.pop(k-24,None)
        b=tracker.b
        if b:
            rho=np.where(precision>0,rho+np.float32(b/fb),0.).astype(np.float32)
        log.write(f'{k} {b} {tracker.n} {tracker.last if tracker.n else -1.} {timing[0]}\n')
        return image,rho,precision
    def setup(slam):
        install(slam)
        model=slam.joint_revision_model
        rows=model.rows
        def observe(poses,patches,intrinsics,r,Ji,Jj,Jz,valid):
            value=rows(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
            head=int(model.jj.max())
            stamps=slam.tstamps_[:head+1]
            if hasattr(stamps,'detach'):stamps=stamps.detach().cpu().numpy()
            t=float(slam.tlist[int(stamps[head])])
            if tracker.last>=t:return value
            ids,inv=torch.unique(model.kk,sorted=True,return_inverse=True)
            q=reliability(model,model.o.covariance_px2,ids,inv)
            pick=(model.ii<model.jj)&(model.jj==head)&(model.raw>0).all(-1)
            mid=patches.shape[-1]//2
            src=patches[0,model.kk,:2,mid,mid]
            z=torch.cat((model.ii[:,None],src,model.targets[0],q[:,None]),1)
            a=z[pick].detach().cpu().numpy().astype(float)
            consumer=session[0].callback.consumer
            course=consumer.stream.course
            pairs=[]
            for i in np.unique(a[:,0].astype(int)):
                xy=a[a[:,0]==i]
                idx=int(stamps[i])
                if len(xy)<12 or idx not in cache:continue
                raw=cache[idx]
                u,v=np.rint(xy[:,1:3]).astype(int).T
                assert (u>=0).all() and (u<raw.shape[1]).all() and (v>=0).all() and (v<raw.shape[0]).all()
                d=np.round(raw[v,u]*fb*16)/16
                R=relative_rotation(float(slam.tlist[idx]),t,course.stamps,course.omega,consumer.T)
                if R is not None:pairs.append((xy[:,1:3],xy[:,3:5],xy[:,5],d,R))
            tracker.add(t,pairs,consumer.K)
            return value
        model.rows=observe
    sparse_frontend.install=setup
    online_runtime.Session.frame=on_frame
