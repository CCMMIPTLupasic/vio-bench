RAY=('raygate','raysoft','rayonly','raycohort','rayperm','rayrow','raymax','rayblend','rayq','rayorbit')

def packet_rays(xy,ids,q,source,clock,consumer,seed):
    """One new target, split by birth frame. No estimator trajectory is read."""
    C=consumer.stream.course
    K=consumer.K
    R,gaps=rotations(clock,K,consumer.T,C.stamps,C.omega)
    score=np.zeros(len(q));mixed=np.zeros_like(score)
    active=np.zeros(len(q),bool)
    direction=np.zeros((len(q),2))
    nearby=np.zeros(len(q))
    for k in np.unique(source):
        idx=np.flatnonzero(source==k)
        if len(idx)<12 or gaps[k]!=gaps[-1]:continue
        e,n,_,_=ray_error(xy[idx,:2],xy[idx,2:],q[idx],K,R[-1].T@R[k])
        if not np.isfinite(e).all():continue
        score[idx]=np.abs(e)
        direction[idx]=n
        mixed[idx]=score[seed.permutation(idx)]
        active[idx]=True
        nearby[idx]=context(e,n,xy[idx,2:])[:,1]
    return np.c_[score,mixed,active,direction,nearby]

def ray_raw(model,q,ids,inv):
    s=model.slam
    head=model.jj.max()
    visible=(model.raw>0).all(-1)
    pick=torch.where(visible&(model.ii<model.jj)&(model.jj==head))[0]
    mid=s.P//2
    src=s.patches_.view(-1,3,s.P,s.P)[model.kk[pick],:2,mid,mid]
    tmp=torch.cat([model.ii[pick,None],model.jj[pick,None],q[pick,None],src,model.targets[0,pick]],dim=1).detach().cpu().numpy().astype(float)
    obs=q.new_zeros((len(ids),6))
    if len(tmp):
        first=int(tmp[:,0].min())
        last=int(tmp[0,1])
        clock=np.array(s.tlist[first:last+1],dtype=float)
        if len(clock)!=last-first+1:raise RuntimeError('Missing exposure time')
        y=packet_rays(tmp[:,3:],None,tmp[:,2],tmp[:,0].astype(int)-first,clock,s.frontend_track_output.consumer,np.random.default_rng([1612,last]))
        obs[inv[pick]]=torch.as_tensor(y,dtype=q.dtype,device=q.device)
    return obs[inv],head

def ray_weights(model,q,ids,inv,mode):
    raw,head=ray_raw(model,q,ids,inv)
    error=raw[:,1 if mode=='rayperm' else 0]
    active=(raw[:,2]>0)&(model.ii!=model.jj)
    if mode=='rayrow':active=active&(model.jj==head)
    e=torch.where(active,error,0.)
    hard=(q>=.85).to(q.dtype)
    reliability=1./(1.+(e/2.)**2)
    if mode=='rayonly':return reliability
    if mode in ('raygate','rayperm'):return hard*(e<2.)
    if mode=='raycohort':return q*(e<2.)
    if mode=='raysoft':return hard*reliability
    if mode=='raymax':return torch.minimum(q,reliability)
    if mode=='rayblend':return torch.where(e>1.,hard,q)*reliability
    if mode=='rayorbit':return q/(1.+(.5*torch.maximum(e,raw[:,5].clamp_min(0)))**2)
    return q*reliability
