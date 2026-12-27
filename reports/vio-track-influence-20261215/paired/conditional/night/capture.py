"""Log only fresh rows at the first linearization of each update, without steering the graph."""
import dataclasses,os
from pathlib import Path
import numpy as np
import torch
from pose_pass import reliability

def latest_revision(model,head):
    valid=(model.buffer.raw_weights>0).all(-1)
    s=model.slam
    rows=(s.jj==head-2)&valid
    pred=model.buffer.prediction
    new=rows&(pred==pred.max())
    old=rows&(pred==pred.max()-2)
    # The target can only be used if the two emissions actually match.
    def gather(mask):
        idx=torch.where(mask)[0]
        if not len(idx):
            return torch.zeros_like(model.targets[0]),torch.zeros_like(model.kk,dtype=torch.bool)
        ids,order=s.kk[idx].sort()
        k=torch.searchsorted(ids,model.kk).clamp_max(len(ids)-1)
        return s.targets[0,idx[order[k]]],ids[k]==model.kk
    a,i=gather(old)
    b,j=gather(new)
    ok=i&j
    return (b-a)*ok[:,None],ok

def install(mode):
    from tools.native_joint import sparse_frontend,live_packets
    assert mode=='capture'
    orig=sparse_frontend.install
    advance=live_packets.LiveCallback.advance
    output=Path(os.environ['ONLINE_TMP'])
    records=[]
    def setup(slam):
        orig(slam)
        model=slam.joint_revision_model
        model.summary['ablation']=mode
        select=model.select
        rows=model.rows
        def choose(*a,**kw):
            out=select(*a,**kw)
            nonlocal spread
            spread=model.o.covariance_px2
            model.o=dataclasses.replace(model.o,covariance_px2=torch.eye(2,device=spread.device,dtype=spread.dtype).expand_as(spread))
            return out
        spread=None
        last=-1
        def observe(poses,patches,intrinsics,r,Ji,Jj,Jz,valid):
            nonlocal last
            value=rows(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
            head=int(model.jj.max())
            if last==head:return value
            assert head>last
            last=head
            ids,inv=torch.unique(model.kk,sorted=True,return_inverse=True)
            q=reliability(model,spread,ids,inv)
            offset,ok=latest_revision(model,head)
            pick=(model.ii<model.jj)&(model.jj==head)&(model.raw>0).all(-1)
            mid=patches.shape[-1]//2
            src=patches[0,model.kk,:,mid,mid]
            t=model.targets[0]
            prev=model.jj==head-2
            J=value[2][0]
            w=value[-1][0,:,0,0]
            leverage=J[:,:,:3].square().sum((1,2))*w
            z=torch.stack([model.ii,model.jj,model.kk,src[:,0],src[:,1],t[:,0],t[:,1],q,offset[:,0],offset[:,1],ok,model.membership,
                r[0,:,0],r[0,:,1],src[:,2],model.pixel_support,model.depth_support,leverage,w],-1)
            records.append(z[pick].detach().cpu().numpy())
            return value
        model.select=choose
        model.rows=observe
        print('INSTALLED',mode,flush=True)
    def step(self,k,slam,image,rho,precision,T_rect_imu,SE3,last):
        answer=advance(self,k,slam,image,rho,precision,T_rect_imu,SE3,last)
        if last:
            a=np.concatenate(records)
            assert np.isfinite(a).all() and len(a)>0
            stats=slam.joint_revision_model.summary
            stats['capture']=dict(observations=len(a),epochs=len(records),double=int(a[:,10].sum()))
            np.savez_compressed(output/'fresh.npz',clock=np.array(slam.tlist,dtype=float),rows=a,K=slam.intrinsics_[0].detach().cpu().numpy())
        return answer
    sparse_frontend.install=setup
    live_packets.LiveCallback.advance=step
