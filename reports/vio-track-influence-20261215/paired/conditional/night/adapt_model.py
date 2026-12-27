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


"""Ablate information about the neighborhood while preserving cohort budgets."""
import torch

PEER = ('peergate','count','shuffled','peersoft','softshuffle','sparsepeer')

def cohort_scores(q,xy,valid,mode,generator=None):
    """Arrays [number of birth frames, points per frame]. No estimated poses."""
    # Direct differences avoid cancellation in distances and exclude the diagonal.
    d2=(xy[:,:,None,:]-xy[:,None,:,:]).square().sum(-1)
    near=(d2>0)&(d2<=20.**2)&valid[:,None,:]
    maximum=torch.where(near,(1-q[:,None,:]),0.).amax(-1)
    gate=(q>=.85)&valid
    # Guard against spurious evidence from a single twitch by capping extra
    # uncertainty. An observation with q=1 never fails the hard test alone.
    amount=torch.minimum(.5*maximum,torch.full_like(maximum,.14))
    if mode=='sparsepeer':
        return torch.where(valid,(q-amount>=.85).to(q.dtype),1.)
    if mode in ('peersoft','softshuffle'):
        factor=1.-maximum
        if mode=='softshuffle':
            idx=torch.rand(q.shape,generator=generator,device=q.device).masked_fill(~gate,2.).argsort(dim=1)
            factor=factor.gather(1,idx.gather(1,(gate.long().cumsum(1)-1).clamp_min(0)))
        return torch.where(valid,gate.to(q.dtype)*factor,1.)
    extra=(q-amount<.85)&gate
    if mode in ('count','shuffled'):
        score=q if mode=='count' else torch.rand(q.shape,generator=generator,device=q.device)
        rank=score.masked_fill(~gate,2.).argsort(1).argsort(1)
        extra=rank<extra.sum(1,keepdim=True)
    return torch.where(valid,(gate&~extra).to(q.dtype),1.)

def peer_weights(model,q,ids,inv,mode):
    s=model.slam
    m=s.M
    mid=s.patches_.shape[-1]//2
    xy=s.patches_.view(-1,3,s.P,s.P)[ids,:2,mid,mid]
    frame,rows=torch.unique(ids//m,sorted=True,return_inverse=True)
    col=ids%m
    dims=(len(frame),m)
    pos=xy.new_zeros((*dims,2))
    pos[rows,col]=xy
    table=q.new_ones(dims)
    live=(model.ii!=model.jj)&(model.raw>0).all(-1)&(model.membership>0)
    active=q.new_zeros(len(ids))
    active.scatter_reduce_(0,inv,live.to(q.dtype),'amax')
    valid=torch.zeros_like(table,dtype=torch.bool)
    valid[rows,col]=active.bool()
    values=q.new_ones(len(ids))
    values.scatter_reduce_(0,inv,q,'amin')
    table[rows,col]=values
    if not hasattr(model,"peer_random"):model.peer_random=torch.Generator(device=q.device).manual_seed(1612)
    local=cohort_scores(table,pos,valid,mode,model.peer_random)
    return torch.where(live,local[rows,col][inv],1.)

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
            R=Rotation.from_quat(a[4:])*Rotation.from_quat(b[4:]).inv()
            self.pos+=R.apply(b[1:4]-self.previous_b[1:4])
        self.previous_a,self.previous_b=a.copy(),b.copy()
        out[1:4]=self.pos
        return out

def graph_pair(slam,mode,folder):
    from tools.native_joint.sparse_frontend import measurements
    main=slam.joint_revision_model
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
    main.select,other.select=gated_pair(main,other,mode)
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
    if mode.startswith("single"):return single(mode)
    assert mode in ADAPTIVE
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

"""Conservative diagonal approximation for spatially correlated image constraints."""
import torch

DENSE=('redundancy','scalar','permute','normalized','redundantgate','singleDensity','singleNormalized','singleQuality','singleScalar','singleGate','singleWeights','singleUnit','singleField')

def discount(xy,pair,col,m,weight,style,sigma=40.,amplitude=.78):
    """Account for coherent evidence, separately for observations of each frame pair."""
    unique,index=torch.unique(pair,sorted=True,return_inverse=True)
    shape=(len(unique),m)
    pos=xy.new_zeros((*shape,2))
    pos[index,col]=xy
    mass=weight.new_zeros(shape)
    mass[index,col]=weight
    D=torch.cdist(pos,pos,p=2,compute_mode='donot_use_mm_for_euclid_dist')
    K=amplitude*torch.exp(-.5*(D/sigma).square())
    # Remove the self term exactly and keep soft memberships.
    rho=(K@mass[:,:,None])[:,:,0]-amplitude*mass
    scale=1./(1.+rho.clamp_min(0))
    total=mass.sum(1,keepdim=True)
    mean=(mass*scale).sum(1,keepdim=True)/total.clamp_min(1.e-8)
    if style in ('scalar','singleScalar'):
        scale=mean.expand_as(scale)
    elif style in ('normalized','singleNormalized'):
        scale=scale/mean.clamp_min(1.e-8)
    elif style=='permute' or style.startswith('singleShuffle'):
        # Move multipliers among active tracks only; preserve weighted total.
        k=torch.arange(m,device=mass.device)[None,:]
        if style.startswith('singleShuffle'):
            # Independent hash ordering by track and frame pair with four fixed seeds.
            seed=int(style[-1])+1
            r=(k+unique[:,None]*100+seed*73771)
            r=(r^(r>>16))*73244475
            r=(r^(r>>16))*73244475
            rnd=(r^(r>>16))%2147483647
            mean=torch.ones_like(mean)
        else:rnd=((k*16807+unique[:,None])*48271)%2147483647
        order=torch.where(mass>0,rnd,2**32).argsort(1)
        rank=(torch.cumsum((mass>0).long(),dim=1)-1).clamp_min(0)
        scale=scale.gather(1,order.gather(1,rank))
        scale=scale*((mean*total)/(mass*scale).sum(1,keepdim=True).clamp_min(1.e-8))
    return torch.where(weight>0,scale[index,col],1.)

def value(model,mode,q):
    if mode=='singleGate':return (q>=.85).to(q.dtype)
    if mode in ('singleWeights','singleField'):return q
    if mode=='singleUnit':return torch.ones_like(q)
    s=model.slam
    mid=s.P//2
    src=s.patches_.view(-1,3,s.P,s.P)[model.kk,:2,mid,mid]
    active=(model.raw>0).all(-1)&(model.ii!=model.jj)
    if mode in ('singleDensity','singleNormalized','singleScalar') or mode.startswith('singleShuffle'):q=torch.ones_like(q)
    if mode=='redundantgate':q=(q>=.85).to(q.dtype)
    w=model.membership*q*active
    return q*discount(src,model.ii.long()*s.N+model.jj.long(),model.kk%s.M,s.M,w,mode)

def solo(model,mode):
    previous=model.select
    cache=None
    stats=torch.zeros(6,dtype=torch.float64,device=model.slam.poses_.device)
    model.summary['ablation']=mode
    def select(*args,**kwargs):
        nonlocal cache
        answer=previous(*args,**kwargs)
        if cache is None or cache[0]!=model.buffer.version:
            ids,inv=torch.unique(model.kk,return_inverse=True,sorted=True)
            q=reliability(model,model.o.covariance_px2,ids,inv)
            factor=normalized(model,q,mode,enter(model,q,mode))
            cache=model.buffer.version,factor
            active=(model.jj==model.jj.max())&(model.ii!=model.jj)&(model.raw>0).all(-1)&(model.membership>0)
            z=active.float()
            stats.add_(torch.stack([z.sum(),(z*q).sum(),(z*factor).sum(),(z*(factor<.5)).sum(),(z*(q<.85)).sum(),(z*(factor<1)).sum()]).double())
        model.membership=model.membership*cache[1]
        return answer
    model.select=select
    model.density_stats=stats
    if mode=='singleField':attach_shift(model,mode)

def single(mode):
    from tools.native_joint import sparse_frontend,live_packets
    setup=sparse_frontend.install
    advance=live_packets.LiveCallback.advance
    def prepare(slam):
        setup(slam)
        solo(slam.joint_revision_model,mode)
        print('INSTALLED',mode,flush=True)
    def step(self,k,slam,image,rho,precision,T_rect_imu,SE3,last):
        v=advance(self,k,slam,image,rho,precision,T_rect_imu,SE3,last)
        if last:
            m=slam.joint_revision_model
            m.summary['density']=m.density_stats.tolist()
        return v
    sparse_frontend.install=prepare
    live_packets.LiveCallback.advance=step

"""One conditional update of a regularized common subpixel offset in each group."""
import torch

FIELD=('field','fieldgate','fieldperm','individual','individualgate','fieldsolo','fieldscalar','fieldsmall','fieldlarge')

def offsets(M,residual,weights,keys,variance):
    """Minimize sum_i w_i ||r_i - M_i[:,:2] u_g||² + sum_g ||u_g||² / variance."""
    labels,idx=torch.unique(keys,sorted=True,return_inverse=True)
    A=M[:,:,:2]
    h=A.transpose(1,2)@A
    g=(A.transpose(1,2)@residual[:,:,None])[:,:,0]
    row=torch.stack([h[:,0,0],h[:,0,1],h[:,1,1],g[:,0],g[:,1]],1)
    totals=row.new_zeros((len(labels),5))
    totals.index_add_(0,idx,row*weights[:,None])
    a,b,c,x,y=totals.unbind(1)
    a=a+1/variance
    c=c+1/variance
    det=(a*c-b.square()).clamp_min(1/variance**2)
    return torch.stack([(c*x-b*y)/det,(a*y-b*x)/det],1)[idx]

def randomize_cells(cell,pair,active,kk):
    """Permute labels among active rows within the same pair; preserve label cardinalities."""
    index=pair*2+active.long()
    old=index.argsort(stable=True)
    key=(kk.long()*1103515245+pair*12345)%2147483647
    p=key.argsort(stable=True)
    new=p[index[p].argsort(stable=True)]
    copy=cell.clone()
    copy[old]=cell[new]
    return copy

def attach_shift(model,mode):
    rows=model.rows
    def adjusted(poses,patches,intrinsics,r,Ji,Jj,Jz,valid):
        res,A,B,Z,w=rows(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
        enabled=(model.ii!=model.jj)&model.pixel_support&(model.membership>0)
        pair=model.ii.long()*model.slam.N+model.jj.long()
        if mode.startswith('individual'):
            keys=torch.arange(len(pair),device=pair.device)
        else:
            mid=patches.shape[-1]//2
            pos=patches[0,model.kk,:2,mid,mid]
            width={'fieldsmall':40,'fieldlarge':120}.get(mode,80)
            xy=(pos/width).floor().long().clamp(0,255)
            cell=xy[:,0]+256*xy[:,1]
            if mode=='fieldperm':cell=randomize_cells(cell,pair,enabled,model.kk)
            keys=pair*(256**2)+cell
        residual=res[0,:,:,0]
        if mode=='fieldscalar':
            # Group-size-only control without shared signed residuals.
            ids,idx=torch.unique(keys,return_inverse=True)
            n=w.new_zeros(len(ids))
            n.index_add_(0,idx,enabled.to(w.dtype))
            factor=torch.where(enabled,2./(1.+n[idx]),1.)
            model.membership=model.membership*factor
            w=w*factor[None,:,None,None]
        else:
            D=model.M[:,:,:2]
            u=offsets(model.M,residual,w[0,:,0,0]*enabled,keys,2.)
            u=u*enabled[:,None]
            model.targets=model.targets-u[None]
            residual=residual-(D@u[:,:,None])[:,:,0]
            res=residual[None,:,:,None]
            s=residual.square().sum(-1)
            robust=(model.nu+model.dims)/(model.nu+s)
            w=(robust*model.membership)[None,:,None,None].expand_as(w)
        s=residual.square().sum(-1)
        cost=.5*(model.nu+model.dims)*torch.log1p(s/model.nu)
        # Ridge is constant for all candidate pose/depth steps within this line search.
        model.data_cost=float((cost*model.membership).double().sum())
        return res,A,B,Z,w
    model.rows=adjusted

"""A fixed decision on a whole packet, computed before pose iteration."""
import dataclasses
import torch

ADAPTIVE=('singleGuard','singleRamp','singleRare','singleSwitchShuffle','dualGuard','dualShuffle','dualUnit','dualSoft','dualRamp','dualFixed','dualClean')

def trigger(model,q):
    use=(model.ii<model.jj)&(model.jj==model.jj.max())&(model.raw>0).all(-1)&(model.membership>0)
    count=use.sum()
    bad=(use&(q<.85)).sum()
    return torch.stack([count,bad])

def enter(model,q,mode):
    counts=trigger(model,q)
    total,bad=counts.tolist()
    needed=(total>0 and 10*bad>=total)
    ratio=bad/max(1,total)
    alpha=float(needed)
    if mode=='dualFixed':alpha=1.
    if mode.endswith('Ramp'):alpha=ratio**2/(.1**2+ratio**2)
    if mode=='singleRare':alpha=float(total>0 and bad*5>=total)
    if not hasattr(model,'gating'):
        model.gating={'updates':0,'active':0,'alpha_sum':0.,'visible':0,'low':0}
    g=model.gating
    g['updates']+=1
    g['active']+=int(needed)
    g['alpha_sum']+=alpha
    g['visible']+=total
    g['low']+=bad
    model.summary['guard']=g
    return alpha

def normalized(model,q,mode,alpha):
    if alpha==0. or mode=='dualUnit':return torch.ones_like(q)
    style='singleShuffle0' if mode.endswith('Shuffle') else 'singleNormalized'
    new=value(model,style,q)
    return 1.+(new-1.)*alpha if alpha!=1. else new

def gated_pair(main,other,mode):
    orig_a,orig_b=main.select,other.select
    cache=None
    main.counts=torch.zeros(6,dtype=torch.float64,device=main.slam.poses_.device)
    def first(*args,**kwargs):
        nonlocal cache
        answer=orig_a(*args,**kwargs)
        if cache is None or cache[0]!=main.buffer.version:
            ids,inv=torch.unique(main.kk,return_inverse=True,sorted=True)
            q=reliability(main,main.o.covariance_px2,ids,inv)
            alpha=enter(main,q,mode)
            a=normalized(main,q,mode,alpha)
            b=(q>=.85).to(q.dtype)
            if mode=='dualSoft':b=q+alpha*(b-q)
            elif mode!='dualFixed':b=1.+alpha*(b-1.)
            active=(main.jj==main.jj.max())&(main.ii!=main.jj)&(main.raw>0).all(-1)&(main.membership>0)
            z=active.float()
            main.counts+=torch.stack([z.sum(),(z*q).sum(),(z*b).sum(),(z*(b<.5)).sum(),(z*(q<.85)).sum(),(z*(b<1)).sum()]).double()
            cache=main.buffer.version,a,b,main.kk
        main.membership=main.membership*cache[1]
        return answer
    def second(*args,**kwargs):
        answer=orig_b(*args,**kwargs)
        if not (cache is not None and cache[0]==other.buffer.version and torch.equal(cache[3],other.kk)):
            raise ValueError('Branches received different track banks')
        other.membership=other.membership*cache[2]
        return answer
    return first,second
