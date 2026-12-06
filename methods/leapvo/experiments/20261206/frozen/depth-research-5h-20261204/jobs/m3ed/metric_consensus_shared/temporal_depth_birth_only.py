"""Recorded metric depth at tracked pixels, coupled to poses and source inverse Z.

No model, GPU, or torch import is needed to sample/inspect observations. Missing
depth stays missing. Tensor operations use the device of the incoming BA state.
"""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


def sample_maps(rho, precision, xy):
    """Nearest recorded pixel; no clamping, interpolation, hole filling or resize."""
    rho=np.asarray(rho);precision=np.asarray(precision);xy=np.asarray(xy,float)
    if rho.ndim!=2 or rho.shape!=precision.shape or xy.ndim!=2 or xy.shape[1]!=2:
        raise ValueError('Expected aligned HxW inverse-depth/precision and Nx2 pixels')
    h,w=rho.shape
    valid=np.isfinite(xy).all(1)
    valid&=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<w)&(xy[:,1]<h)
    rounded=np.rint(np.where(valid[:,None],xy,0)).astype(np.int64)
    valid&=(rounded[:,0]>=0)&(rounded[:,0]<w)&(rounded[:,1]>=0)&(rounded[:,1]<h)
    measurement=np.zeros(len(xy),np.float64);weight=np.zeros(len(xy),np.float64)
    ids=np.flatnonzero(valid);x,y=rounded[ids].T
    measurement[ids]=rho[y,x];weight[ids]=precision[y,x]
    valid&=np.isfinite(measurement)&np.isfinite(weight)&(measurement>0)&(weight>0)
    measurement[~valid]=0;weight[~valid]=0
    return measurement,weight,valid


def geometry(poses,patches,intrinsics,ii,jj,kk):
    """Inverse target Z and analytic Jacobians for left SE3 [translation,rotation].

    poses: T_cw. Source point: K_i^-1 uv_i / rho_i. Depth observation is
    in target camera j, so it cannot be copied directly into source rho_i.
    """
    import torch
    matrix=poses.matrix() if hasattr(poses,'matrix') else poses
    if matrix.ndim!=4 or matrix.shape[0]!=1 or matrix.shape[-2:]!=(4,4):
        raise ValueError('Expected batch-one camera-from-world 4x4 poses')
    mid=patches.shape[-1]//2
    p=patches[0,kk,:,mid,mid]
    K=intrinsics[0,ii]
    R_i=matrix[0,ii,:3,:3];R_j=matrix[0,jj,:3,:3]
    t_i=matrix[0,ii,:3,3];t_j=matrix[0,jj,:3,3]
    R=R_j@R_i.transpose(-1,-2);t=t_j-(R@t_i[...,None])[...,0]
    good=torch.isfinite(p).all(-1)&torch.isfinite(K).all(-1)&(p[:,2]>0)&(K[:,0]>0)&(K[:,1]>0)
    rho=torch.where(good,p[:,2],torch.ones_like(p[:,2]))
    ray=torch.stack([(p[:,0]-K[:,2])/K[:,0],(p[:,1]-K[:,3])/K[:,1],torch.ones_like(rho)],-1)
    Xi=ray/rho[:,None];Xj=(R@Xi[...,None])[...,0]+t
    good&=torch.isfinite(Xj).all(-1)&(Xj[:,2]>1e-4)
    Z=torch.where(good,Xj[:,2],torch.ones_like(rho))
    pred=1/Z
    zero=torch.zeros_like(Z);invz2=1/Z.square()
    # d(1/Zj) / d(left perturbation of target pose).
    Jj=torch.stack([zero,zero,-invz2,-Xj[:,1]*invz2,Xj[:,0]*invz2,zero],-1)
    skew=torch.stack([zero,-Xi[:,2],Xi[:,1],Xi[:,2],zero,-Xi[:,0],-Xi[:,1],Xi[:,0],zero],-1).reshape(-1,3,3)
    q=torch.stack([zero,zero,-invz2],-1)
    Ji_t=-(q[:,None,:]@R)[:,0]
    Ji_r=(q[:,None,:]@R@skew)[:,0]
    Ji=torch.cat([Ji_t,Ji_r],-1)
    # d(1/Zj) / d rho_i, holding poses fixed.
    Jz=((R@ray[...,None])[:,2,0]/(rho*Z).square())[:,None]
    pred=torch.where(good,pred,torch.zeros_like(pred))
    Ji=torch.where(good[:,None],Ji,torch.zeros_like(Ji))
    Jj=torch.where(good[:,None],Jj,torch.zeros_like(Jj))
    Jz=torch.where(good[:,None],Jz,torch.zeros_like(Jz))
    return pred,Ji,Jj,Jz,good


class TrackedDepth:
    """Bounded CPU map cache and latest auditable per-observation depth snapshot."""
    def __init__(self,loader,*,cache_frames=32,huber_sigma=3.,max_precision=1e6,
                 timestamps=None,out=None,dump_history=False,final_snapshot=False,
                 reuse_observations=False):
        if (cache_frames<1 or not np.isfinite(huber_sigma) or huber_sigma<=0
                or not np.isfinite(max_precision) or not 0<max_precision<=np.finfo(np.float32).max/100):
            raise ValueError('Positive cache size and robust threshold required')
        self.loader=loader;self.cache_frames=cache_frames;self.huber_sigma=huber_sigma
        self.max_precision=max_precision
        self.timestamps=np.asarray(timestamps) if timestamps is not None else None
        self.cache=OrderedDict();self.out=Path(out) if out else None
        self.dump_history=dump_history;self.summary=dict(ba_calls=0,peak_cached_maps=0,peak_cached_bytes=0)
        self.latest=None
        self.final_snapshot = final_snapshot
        self.reuse_observations = reuse_observations
        self._last_observations = None

    def _map(self,frame):
        frame=int(frame)
        if frame in self.cache:self.cache.move_to_end(frame);return self.cache[frame]
        rho,precision=self.loader(frame)
        if np.asarray(rho).shape!=np.asarray(precision).shape:
            raise ValueError('Depth/precision map shape mismatch')
        self.cache[frame]=(rho,precision)
        while len(self.cache)>self.cache_frames:self.cache.popitem(last=False)
        self.summary['peak_cached_maps']=max(self.summary['peak_cached_maps'],len(self.cache))
        self.summary['peak_cached_bytes']=max(self.summary['peak_cached_bytes'],sum(a.nbytes+b.nbytes for a,b in self.cache.values()))
        return rho,precision

    def sample(self,frames,xy):
        frames=np.asarray(frames);xy=np.asarray(xy)
        rho=np.zeros(len(frames));precision=np.zeros(len(frames));valid=np.zeros(len(frames),bool)
        for f in np.unique(frames):
            ids=np.flatnonzero(frames==f)
            rho[ids],precision[ids],valid[ids]=sample_maps(*self._map(f),xy[ids])
        return rho,precision,valid

    def _observations(self, point, dst, xy):
        # The registered maps are immutable within a run. Cache one exact edge list.
        if self._last_observations is not None:
            old_point, old_dst, old_xy, values = self._last_observations
            if (np.array_equal(point, old_point) and np.array_equal(dst, old_dst)
                    and np.array_equal(xy, old_xy)):
                return values
        measurement,precision,available=self.sample(dst,xy)
        precision=np.minimum(precision,self.max_precision)
        # One recorded sample per point/time pair, even if BA contains repeated edges.
        keys=np.stack([point,dst],axis=1)
        _,last=np.unique(keys[::-1],axis=0,return_index=True)
        unique=np.zeros(len(point),bool);unique[len(point)-1-last]=True
        values = measurement, precision, available, unique
        if self.reuse_observations:
            self._last_observations = point.copy(), dst.copy(), xy.copy(), values
        return values

    def rows(self,poses,patches,intrinsics,targets,visual_weights,ii,jj,kk,*,frame,birth_weights=None):
        import torch
        cpu=lambda x:x.detach().cpu().numpy()
        src,dst,point=map(cpu,(ii,jj,kk));xy=cpu(targets[0]);active=(cpu(visual_weights[0,...,0])>0).any(-1)
        measurement, precision, available, unique = self._observations(point, dst, xy)
        pred,Ji,Jj,Jz,projectable=geometry(poses,patches,intrinsics,ii,jj,kk)
        accepted=available&active&unique&(src!=dst)&cpu(projectable)
        from depth_policies import apply
        accepted = apply(self,poses,patches,intrinsics,targets,ii,jj,kk,accepted,birth_weights,measurement,precision,pred,frame,'metric_consensus')
        target=torch.as_tensor(measurement,device=pred.device,dtype=pred.dtype)
        prec=torch.as_tensor(precision,device=pred.device,dtype=pred.dtype)
        mask=torch.as_tensor(accepted,device=pred.device)
        residual=target-pred
        normalized=residual.abs()*torch.sqrt(prec)
        robust=torch.clamp(self.huber_sigma/normalized.clamp_min(1e-12),max=1.)
        effective=torch.where(mask,prec*robust,torch.zeros_like(prec))
        effective=effective*torch.as_tensor(self._research_precision_scale,device=pred.device,dtype=pred.dtype)
        residual=torch.where(mask,residual,torch.zeros_like(residual))
        # Zero rejected Jacobians too: 0 * NaN must never enter the normal system.
        Ji=torch.where(mask[:,None],Ji,torch.zeros_like(Ji));Jj=torch.where(mask[:,None],Jj,torch.zeros_like(Jj));Jz=torch.where(mask[:,None],Jz,torch.zeros_like(Jz))
        observed_z=np.full(len(point),np.nan);observed_z[available]=1/measurement[available]
        prediction=cpu(pred);predicted_z=np.full(len(point),np.nan);ok=prediction>0;predicted_z[ok]=1/prediction[ok]
        self.latest=dict(source_frame=src,target_frame=dst,point_id=point,xy=xy,
            observed_z_m=observed_z,predicted_z_m=predicted_z,inverse_depth_precision=precision,
            depth_available=available,visual_accepted=active,unique=unique,
            projectable=cpu(projectable),factor_accepted=accepted,effective_precision=cpu(effective),
            normalized_residual=cpu(normalized),frame=np.array(int(frame)))
        if self.timestamps is not None:
            self.latest.update(source_time_s=self.timestamps[src],target_time_s=self.timestamps[dst])
        birth_available=(cpu(birth_weights)>0) if birth_weights is not None else np.zeros(len(point),bool)
        self.latest['birth_depth_available']=birth_available
        self.summary.update(ba_calls=self.summary['ba_calls']+1,frame=int(frame),
            observations=len(point),available=int(available.sum()),accepted=int(accepted.sum()),
            accepted_without_birth_depth=int((accepted&~birth_available).sum()),
            self_or_duplicate=int(((src==dst)|~unique).sum()),
            robust_downweighted=int((accepted&(cpu(robust)<1)).sum()))
        if self.out:
            if self.final_snapshot and not self.dump_history:
                # CPU tensor views can change before the caller flushes the last BA.
                for key in ('source_frame', 'target_frame', 'point_id', 'xy'):
                    self.latest[key] = self.latest[key].copy()
            else:
                self.flush_snapshot()
                if self.dump_history:
                    self._save(self.out/'track_depth'/f'frame_{int(frame):06d}.npz')
        return residual[None,:,None,None],Ji[None,:,None,:],Jj[None,:,None,:],Jz[None,:,None,:],effective[None,:,None,None]

    def flush_snapshot(self):
        from depth_policies import flush_history
        flush_history(self)
        if self.out is None or self.latest is None:
            return
        self._save(self.out / 'track_depth_latest.npz')
        (self.out / 'track_depth_summary.json').write_text(json.dumps(self.summary, indent=2) + '\n')

    def _save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,**self.latest)
        tmp.replace(path)
