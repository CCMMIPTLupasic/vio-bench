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
