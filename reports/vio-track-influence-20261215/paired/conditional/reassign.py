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
