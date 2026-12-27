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
