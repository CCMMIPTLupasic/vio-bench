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
