"""One CT3 / SuperPoint / stereo stream, two local graph states and an IMU step combiner."""
import copy
import dataclasses
import os
from pathlib import Path
from types import MethodType,SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from pose_pass import reliability


class Integrator:
    """Combine ordered body poses without using future estimates or ground truth."""
    def __init__(self):
        self.previous_a=self.previous_b=self.pos=None
    def push(self,a,b):
        if (a.shape!=(8,) or b.shape!=(8,) or not np.isfinite([a,b]).all() or a[0]!=b[0]):
            raise ValueError('Two finite TUM poses with a common clock required')
        out=a.copy()
        if self.previous_a is None:
            self.pos=a[1:4].copy()
        else:
            if a[0]<=self.previous_a[0]:raise ValueError('Non-monotone output clock')
            R=Rotation.from_quat(self.previous_a[4:])*Rotation.from_quat(self.previous_b[4:]).inv()
            self.pos+=R.apply(b[1:4]-self.previous_b[1:4])
        self.previous_a,self.previous_b=a.copy(),b.copy()
        out[1:4]=self.pos
        return out

def graph_pair(slam,mode,folder):
    from tools.native_joint.sparse_frontend import measurements
    main=slam.joint_revision_model
    main.counts=torch.zeros(6,dtype=torch.float64,device=slam.poses_.device)
    other=copy.copy(main)
    other._measurements=MethodType(measurements,other)
    other.out=None
    other.summary=main.summary.copy()
    primary=slam.gyro_bias_ba
    secondary=copy.copy(primary)
    secondary.summary=primary.summary.copy()
    secondary.bias=primary.bias.copy()
    secondary.out=folder/'gyro2'
    secondary.out.mkdir()
    assert primary.mode=='estimate' and not slam.gyro_prior
    # Raw packet cache, calibrated depth, motion membership and IMU preintegration
    # are data-only. Pose/depth iterates, line search and gyro bias are separate.
    select_a,select_b=main.select,other.select
    def select_main(*args,**kw):
        answer=select_a(*args,**kw)
        C=main.o.covariance_px2
        main.o=dataclasses.replace(main.o,covariance_px2=torch.eye(2,dtype=C.dtype,device=C.device).expand_as(C))
        return answer
    def select_other(*args,**kw):
        answer=select_b(*args,**kw)
        if mode!='sharedpixel':
            ids,inv=torch.unique(other.kk,return_inverse=True,sorted=True)
            trust=reliability(other,other.o.covariance_px2,ids,inv)
            if mode.startswith('permu'):
                trust=reassign(other,ids,inv,trust,0)
            factor=strength(trust,mode)
            accumulate(main,other,trust,factor)
            other.membership=other.membership*factor
        return answer
    main.select,other.select=select_main,select_other
    main.summary['ablation']=mode
    init,update=slam.init_motion,slam.update
    module=update.__func__.__globals__
    SE3=module['SE3']
    x=SimpleNamespace(poses=slam.poses_.clone(),patches=slam.patches_.clone(),count=0)
    slam.second_solution=x
    def both_init():
        init()
        n=slam.n
        x.patches[n]=slam.patches_[n]
        if slam.is_initialized:
            empty=slam.dprior_[n*slam.M:(n+1)*slam.M]<=0
            x.patches[n,empty,2]=torch.median(x.patches[n-3:n,:,2])
        original=slam.poses_
        try:
            slam.poses_=x.poses
            init()
        finally:slam.poses_=original
    def both_update():
        update()
        n=slam.n
        steps=module['budget'](n,slam.cfg.slam.num_init,slam.kf_stride,slam.cfg.slam.ITER,0)
        if not steps:return
        G=SE3(x.poses.view(1,slam.N,7))
        patches=x.patches.view(1,slam.N*slam.M,3,slam.P,slam.P)
        try:
            slam.joint_revision_model,slam.gyro_bias_ba=other,secondary
            for _ in range(steps):
                G,patches=module['BA'](G,patches,slam.intrinsics.detach(),slam.targets.detach(),slam.weights.detach(),1.e-4,
                        slam.ii,slam.jj,slam.kk,[0,0,slam.wd,slam.ht],ep=10,
                        fixedp=max(1,n-slam.cfg.slam.OPTIMIZATION_WINDOW),structure_only=False,loss=slam.cfg.slam.LOSS)
                x.count+=1
                if other.step_alpha==0.:break
            x.poses[:]=G.vec().reshape(slam.N,7)
            x.patches[:]=patches.reshape_as(x.patches)
        finally:slam.joint_revision_model,slam.gyro_bias_ba=main,primary
    slam.init_motion,slam.update=both_init,both_update


def attach_pair(cb,folder):
    from tools.native_joint.live_packets import LivePackets
    from tools.native_joint.anchor_stream import Anchor
    from tools.native_joint.streaming import StreamTuning
    a=cb.consumer
    assert cb.anchor_lag and a.preview is None
    course=a.stream.course
    # Use a second CPU state machine, running synchronously in the first
    # consumer's FIFO worker. Each observation packet is computed just once.
    tuning=StreamTuning(**cb._tuning)
    b=LivePackets(folder/'pooled.txt',a.T,a.K,course.stamps,course.omega,a.stream.tilt.force,a.sample_maps,tuning=tuning)
    b.anchor=Anchor()
    cache={}
    capture=SimpleNamespace()
    capture.submit=lambda k,frame,packet,start,poses,current:cache.__setitem__(k,(poses,current))
    capture.close=lambda k:None
    process=a._process
    emit=a._emit
    emit_b=b._emit
    combiner=Integrator()
    base_file=(folder/'groups.txt').open('x')
    holder=[]
    def on_b(rows,k):
        if len(rows):
            assert not holder
            holder.append((k,rows))
        return emit_b(rows,k)
    def on_a(rows,k):
        if not len(rows):return emit(rows,k)
        trigger,alt=holder.pop()
        assert trigger==k and len(rows)==len(alt)
        out=[]
        for u,v in zip(rows,alt):
            base_file.write(' '.join(f'{item:.17g}' for item in u)+' '+str(k)+'\n')
            out.append(combiner.push(u,v))
        return emit(np.array(out),k)
    def both(k,frame,packet,start,poses,current):
        y,now=cache.pop(k)
        if k-2 in a.observations:b.observations[k-2]=a.observations[k-2]
        b._process(k,frame,packet,start,y,now)
        process(k,frame,packet,start,poses,current)
        assert not holder
    a._process,a._emit,b._emit=both,on_a,on_b
    def finish(k):
        assert not cache and not holder
        base_file.close()
        stats=b.close(k)
        assert stats['emitted']==a.emitted
        return stats
    cb._secondary,cb._finish=capture,finish

def install(mode):
    from tools.native_joint import sparse_frontend,live_packets,online_runtime
    assert mode.startswith(('power','permu','gate'))
    folder=Path(os.environ['ONLINE_TMP'])
    original=sparse_frontend.install
    advance=live_packets.LiveCallback.advance
    init=online_runtime.Session.__init__
    def start(self,*args,**kw):
        init(self,*args,**kw)
        self.callback._tuning=self.parameters['stream_tuning']
    def prepare(slam):
        original(slam)
        graph_pair(slam,mode,folder)
        print('INSTALLED',mode,flush=True)
    def step(self,k,slam,image,rho,precision,T_rect_imu,SE3,last):
        if not hasattr(self,'_secondary'):attach_pair(self,folder)
        temp=copy.copy(self)
        temp.consumer=self._secondary
        view=SimpleNamespace(poses_=slam.second_solution.poses,n=slam.n,kf_stride=slam.kf_stride,tlist=slam.tlist,is_initialized=slam.is_initialized)
        advance(temp,k,view,image,rho,precision,T_rect_imu,SE3,last)
        result=advance(self,k,slam,image,rho,precision,T_rect_imu,SE3,last)
        if last:
            st=self._finish(k)
            slam.joint_revision_model.summary['shared']=dict(secondary=st,steps=slam.second_solution.count,counts=slam.joint_revision_model.counts.tolist())
        return result
    sparse_frontend.install=prepare
    live_packets.LiveCallback.advance=step
    online_runtime.Session.__init__=start

"""Permute the score only on valid associations under exact nuisance strata."""

def derange(groups, rng):
    # A random cycle in each stratum. Singletons are unchanged.
    x=np.arange(len(groups))
    if not len(x):return x
    _,labels=np.unique(groups,axis=0,return_inverse=True)
    labels=labels.ravel()
    order=np.lexsort((rng.random(len(x)),labels))
    start=np.r_[0,np.flatnonzero(np.diff(labels[order]))+1]
    end=np.r_[start[1:],len(x)]
    src=np.arange(len(x))+1
    src[end-1]=start
    x[order]=order[src]
    return x


def reassign(model,ids,inv,trust,seed):
    """Match the birth frame and number of usable revised observations."""
    valid=(model.raw>0).all(-1)&(model.ii!=model.jj)
    eligible=valid&(model.o.valid_revision_count>=2)
    per=torch.zeros(len(ids),device=ids.device,dtype=torch.long)
    per.index_add_(0,inv,eligible.long())
    birth=torch.empty_like(per)
    birth.scatter_(0,inv,model.ii)
    scores=torch.ones(len(ids),device=ids.device,dtype=trust.dtype)
    cross=model.ii!=model.jj
    scores.scatter_(0,inv[cross],trust[cross])
    labels=torch.stack([birth,per],1).cpu().numpy()
    rng=np.random.default_rng([31571,int(model.jj.max()),seed])
    k=torch.as_tensor(derange(labels,rng),device=ids.device)
    return torch.where(cross,scores[k][inv],1.)

import torch
def strength(q,mode):
    if mode.startswith('gate'):
        return (q>=int(mode[4:])/100.).to(q.dtype)
    return q.pow(int(mode[5:]))

def accumulate(main,model,trust,factor):
    # Latest-frame canonical observations, counted once per successful select.
    use=(model.ii!=model.jj)&(model.jj==model.jj.max())&(model.raw>0).all(-1)&(model.membership>0)
    z=use.float()
    m=model.membership*z
    stats=torch.stack([z.sum(),(z*trust).sum(),(z*factor).sum(),(z*(factor<.5)).sum(),m.sum(),(m*factor).sum()])
    main.counts+=stats.detach().double()
