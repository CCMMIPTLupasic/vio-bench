"""Isolated hook for the Balanced online adapter, no second tracking pass."""
import copy,dataclasses,inspect,os
from pathlib import Path
import numpy as np
import torch
from pose_pass import normal_blocks,solve,reliability,apply_time_deltas

def linearize(slam,SE3,mode):
    from tools.native_joint.sparse_frontend import measurements
    model=slam.joint_revision_model
    # Canonical row selection and all measurements are from the most recent BA call.
    # Removal of old factors after BA must not be used to index the retained tensors.
    n=slam.n
    fixed=model.state[3]
    assert n>fixed and int(model.jj.max())==n-1 and int(model.ii.max())<n
    poses=SE3(slam.poses)
    patches=slam.patches
    K=slam.intrinsics
    pops=inspect.getclosurevars(model.project).nonlocals['pops']
    coords,v,jac=pops.transform(poses,patches,K,model.ii,model.jj,model.kk,jacobian=True)
    mid=coords.shape[3]//2
    c=coords[:,:,mid,mid,:]
    r=model.targets-c
    lo,bot,hi,top=model.bounds
    ok=(r.norm(dim=-1)<250)&(c[...,0]>lo)&(c[...,0]<hi)&(c[...,1]>bot)&(c[...,1]<top)
    v=v*ok.float()
    r=r*v[...,None]
    ids,inv=torch.unique(model.kk,sorted=True,return_inverse=True)
    assert torch.equal(ids,model.birth_ids)
    d=patches[0,ids,2,mid,mid]
    # The branch uses its own weights and geometry. No calls to the bias solver.
    branch=copy.copy(model)
    branch.summary={}
    branch._measurements=lambda: measurements(branch)
    birth=branch.birth(ids,d,model.birth_prior,model.birth_precision)
    scope=type(model).rows.__globals__
    student=scope['student_t_torch']
    cov=model._spread
    trust=reliability(model,cov,ids,inv)
    matrices={}
    dual=(mode=='diagnostic')
    options=['unit','pixel','pooled'] if dual else [mode.split('-')[0]]
    for opt in options:
        branch.o=dataclasses.replace(model.o,covariance_px2=(model.o.covariance_px2 if opt=='unit' else cov))
        branch.membership=model.membership
        if opt=='unit':
            branch.data_version=branch.buffer.version
            rows=branch.rows(poses,patches,K,r,*jac,v)
        else:
            if opt=='pixel' or not dual:
                branch.data_version=-1
                spread_rows=branch.rows(poses,patches,K,r,*jac,v)
            rows=spread_rows
            if opt=='pooled':
                rows=(*rows[:-1],rows[-1]*trust[None,:,None,None])
        h=normal_blocks(rows,model.ii-fixed,model.jj-fixed,inv,n-fixed,len(ids),birth,model.birth_prior-d,dual or mode.endswith('-schur'))
        for key,value in h.items():
            name=opt+'-'+key
            if dual or name==mode: matrices[name]=value
    R=SE3(slam.poses_[fixed:n]).inv().matrix().detach().cpu().numpy()[:,:3,:3].astype(float)
    return solve(matrices,R)

def install(mode):
    from tools.native_joint import sparse_frontend,live_packets
    assert mode=='diagnostic' or mode in [a+'-'+b for a in ('unit','pixel','pooled') for b in ('fixed','schur')]
    original=sparse_frontend.install
    advance=live_packets.LiveCallback.advance
    target=Path(os.environ['ONLINE_TMP'])
    def init(slam):
        original(slam)
        model=slam.joint_revision_model
        assert model.packet_motion and model.sigma==1
        select=model.select
        def select_base(*args,**kwargs):
            result=select(*args,**kwargs)
            model._spread=model.o.covariance_px2
            C=torch.eye(2,device=model._spread.device,dtype=model._spread.dtype)
            model.o=dataclasses.replace(model.o,covariance_px2=C.expand_as(model._spread))
            return result
        model.select=select_base
        model.summary['ablation']=mode
        print('INSTALLED',mode,flush=True)
    def step(self,k,slam,image,rho,precision,T_rect_imu,SE3,last):
        consumer=self.consumer
        if not hasattr(self,'conditional_pending'):
            self.conditional_pending={}
            self.published=0
            self.offsets={}
            self.samples=[]
            self.windows=[]
            self.counter=0
            emit=consumer._emit
            def output(rows,available):
                if not len(rows):return emit(rows,available)
                first,updates=self.conditional_pending.pop(available)
                assert first+len(rows)==available+1 and consumer.anchor is not None
                R=consumer.anchor.rotation.as_matrix()
                rows=np.array(rows,copy=True)
                payload={}
                for name,increments in updates.items():
                    update=increments@R.T
                    if not self.published:update[0]=0
                    offset=self.offsets.get(name,np.zeros(3))+np.cumsum(update,axis=0)
                    self.offsets[name]=offset[-1].copy()
                    payload[name]=offset
                if mode=='diagnostic':
                    self.samples.append(payload)
                else:
                    rows[:,1:4]+=payload[mode]
                self.published+=len(rows)
                return emit(rows,available)
            consumer._emit=output
        first=self.head
        while first<=k and slam.tlist[first]<self.start_time:first+=1
        if slam.is_initialized and first<=k and (last or k%2==0):
            if k%2==0:
                with torch.no_grad():
                    shifts=linearize(slam,SE3,mode)
                self.windows.append(len(next(iter(shifts.values()))))
                self.counter+=1
                corrections={}
                for name,delta in shifts.items():
                    corrections[name]=apply_time_deltas(delta,k+1,first,k)
                    if mode=='diagnostic':
                        for lag in (2,4,6):
                            corrections[name+'-delay'+str(lag)]=apply_time_deltas(delta,k+1,first,k,lag)
                self.method_names=list(corrections)
            else:
                corrections={k0:np.zeros((1,3)) for k0 in self.method_names}
            self.conditional_pending[k]=(first,corrections)
        stats=advance(self,k,slam,image,rho,precision,T_rect_imu,SE3,last)
        if last:
            assert not self.conditional_pending and self.published==stats['emitted']
            model=slam.joint_revision_model
            model.summary['conditional']=dict(steps=self.counter,window_min=min(self.windows),window_max=max(self.windows),outputs=self.published)
            if mode=='diagnostic':
                arr={name:np.concatenate([x[name] for x in self.samples]) for name in self.method_names}
                assert all(x.shape==(self.published,3) and np.isfinite(x).all() for x in arr.values())
                np.savez_compressed(target/'conditional.npz',**arr)
        return stats
    sparse_frontend.install=init
    live_packets.LiveCallback.advance=step
