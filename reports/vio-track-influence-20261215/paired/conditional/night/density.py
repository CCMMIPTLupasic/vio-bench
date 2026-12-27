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
    elif style=='permute':
        # Move multipliers among active tracks only; preserve weighted total.
        k=torch.arange(m,device=mass.device)[None,:]
        rnd=((k*16807+unique[:,None])*48271)%2147483647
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
    if mode in ('singleDensity','singleNormalized','singleScalar'):q=torch.ones_like(q)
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
            factor=value(model,mode,q)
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
