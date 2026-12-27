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

def controls(model,ids,inv,n,C,trust):
    dev=C.device
    valid=(model.raw>0).all(-1)&(model.ii!=model.jj)
    count=model.o.valid_revision_count
    eligible=valid&(count>=2)
    rows=torch.stack([model.ii,model.jj,count.long(),valid.long()],1)
    per=torch.zeros(len(ids),device=dev,dtype=torch.long)
    per.index_add_(0,inv,eligible.long())
    birth=torch.empty_like(per)
    birth.scatter_(0,inv,model.ii)
    tracks=torch.stack([birth,per],1)
    scores=torch.ones(len(ids),device=dev,dtype=C.dtype)
    cross=model.ii!=model.jj
    scores.scatter_(0,inv[cross],trust[cross])
    rows,tracks=rows.cpu().numpy(),tracks.cpu().numpy()
    for seed in range(4):
        rng=np.random.default_rng([31571,n,seed])
        j=torch.as_tensor(derange(rows,rng),device=dev)
        k=torch.as_tensor(derange(tracks,rng),device=dev)
        yield seed,C[j],trust[j],torch.where(cross,scores[k][inv],1.)
