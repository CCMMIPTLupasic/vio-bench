"""Opt-in image remeasurement seeded by IMU/VI geometry; never fabricates pixels.

Raw CT3 targets stay immutable. New pixels require forward/backward LK AND an
appearance improvement over raw CT3. First-accepted GraphVIO factors are frozen:
only observations not yet ingested are eligible. No torch/model import on CPU.
"""
from collections import OrderedDict,Counter
from dataclasses import dataclass,asdict
from pathlib import Path
import json
import numpy as np
from fast_front import camera_matrix

@dataclass(frozen=True)
class RefineConfig:
    patch_radius:int=5
    min_texture_std:float=8.
    min_ncc:float=.85
    min_ncc_gain:float=.03
    max_edit_px:float=12.
    max_seed_error_px:float=12.
    max_fb_px:float=.75
    min_disagreement_px:float=1.
    max_disagreement_px:float=64.
    lk_levels:int=2
    image_cache_frames:int=32

    def __post_init__(self):
        if (self.patch_radius<2 or self.lk_levels<0 or self.image_cache_frames<2
                or not -1<=self.min_ncc<=1 or not 0<=self.min_ncc_gain<=2
                or not all(np.isfinite(x) and x>0 for x in [self.min_texture_std,self.max_edit_px,self.max_seed_error_px,self.max_fb_px,self.min_disagreement_px,self.max_disagreement_px])
                or self.max_disagreement_px<self.min_disagreement_px):
            raise ValueError('Invalid image-refinement configuration')

def project_camera(Tji,xy,rho,Ki,Kj):
    """Tji maps source optical coordinates to target optical coordinates."""
    xy=np.asarray(xy,float);rho=np.asarray(rho,float);T=np.asarray(Tji,float)
    K1=camera_matrix(Ki);K2=camera_matrix(Kj)
    if T.shape!=(4,4) or not np.isfinite(T).all():raise ValueError('Invalid camera transform')
    if xy.ndim!=2 or xy.shape[1]!=2 or rho.shape!=(len(xy),):raise ValueError('Invalid point arrays')
    good=np.isfinite(xy).all(1)&np.isfinite(rho)&(rho>0)
    X=(np.c_[xy,np.ones(len(xy))]@np.linalg.inv(K1).T)/np.where(good,rho,1.)[:,None]
    X=X@T[:3,:3].T+T[:3,3];good&=np.isfinite(X).all(1)&(X[:,2]>1e-4)
    uv=X@K2.T;out=np.full_like(xy,np.nan);out[good]=uv[good,:2]/uv[good,2:]
    return out

def propagate_body(first,gravity,measurement):
    from imu_factor_reference import BodyState
    from scipy.spatial.transform import Rotation
    m=measurement;g=np.asarray(gravity,float);dt=float(m.dt)
    correction=m.bias_jacobian@(first.bias-m.bias_reference)
    dR=m.delta_R@Rotation.from_rotvec(correction[:3]).as_matrix()
    dp=m.delta_p+correction[3:6];dv=m.delta_v+correction[6:9]
    return BodyState(first.R@dR,first.p+first.v*dt+.5*g*dt*dt+first.R@dp,
                     first.v+g*dt+first.R@dv,first.bias.copy())

def _patch(image,xy,radius):
    import cv2
    x,y=xy;h,w=image.shape
    if not np.isfinite(xy).all() or x<radius+1 or y<radius+1 or x>=w-radius-1 or y>=h-radius-1:return None
    return cv2.getRectSubPix(image,(2*radius+1,2*radius+1),(float(x),float(y))).astype(float)

def _score(a,b):
    if a is None or b is None:return -1.
    a=a-a.mean();b=b-b.mean();d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/d) if d>1e-8 else -1.

def refine_pair(source,target,anchor,raw,predicted,config=RefineConfig()):
    import cv2
    a=np.asarray(source);b=np.asarray(target);p=np.asarray(anchor,np.float32);z=np.asarray(raw);seed=np.asarray(predicted,np.float32)
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.ndim!=2 or b.shape!=a.shape:raise ValueError('Expected same-size grayscale uint8 images')
    if not np.issubdtype(z.dtype,np.floating):raise ValueError('Expected floating-point raw observations')
    if p.shape!=z.shape or seed.shape!=z.shape or z.ndim!=2 or z.shape[1]!=2:raise ValueError('Expected Nx2 pixels')
    out=z.copy();N=len(z);accepted=np.zeros(N,bool);candidate=np.full_like(z,np.nan);scores=np.full((N,3),np.nan);reason=np.full(N,'no_prediction',dtype='U32')
    delta=np.linalg.norm(seed-z,axis=1);finite=np.isfinite(seed).all(1)&np.isfinite(z).all(1)&np.isfinite(p).all(1)
    reason[finite]='small_disagreement';eligible=finite&(delta>=config.min_disagreement_px)&(delta<=config.max_disagreement_px)
    reason[finite&(delta>config.max_disagreement_px)]='prediction_far'
    ids=[]
    for i in np.flatnonzero(eligible):
        patch=_patch(a,p[i],config.patch_radius)
        if patch is None or _patch(b,seed[i],config.patch_radius) is None:reason[i]='border';continue
        if patch.std()<config.min_texture_std:reason[i]='no_texture';continue
        ids.append(i)
    if not ids:return out,dict(accepted=accepted,candidate=candidate,scores=scores,reason=reason,predicted=seed.copy())
    ids=np.asarray(ids);opts=dict(winSize=(21,21),maxLevel=config.lk_levels,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=1e-4)
    q,status,_=cv2.calcOpticalFlowPyrLK(a,b,p[ids,None,:].copy(),seed[ids,None,:].copy(),**opts)
    reason[ids]='lk_failed'
    if q is None:return out,dict(accepted=accepted,candidate=candidate,scores=scores,reason=reason,predicted=seed.copy())
    q=q.reshape(-1,2);valid=status.ravel().astype(bool)&np.isfinite(q).all(1);safe=q.copy();safe[~valid]=p[ids][~valid]
    back,bs,_=cv2.calcOpticalFlowPyrLK(b,a,safe[:,None,:].copy(),p[ids,None,:].copy(),**opts)
    if back is None:return out,dict(accepted=accepted,candidate=candidate,scores=scores,reason=reason,predicted=seed.copy())
    fb=np.linalg.norm(back.reshape(-1,2)-p[ids],axis=1)
    for n,i in enumerate(ids):
        candidate[i]=q[n]
        if not valid[n] or not bs[n,0] or not np.isfinite(fb[n]) or fb[n]>config.max_fb_px:reason[i]='forward_backward';continue
        if np.linalg.norm(q[n]-z[i])>config.max_edit_px or np.linalg.norm(q[n]-seed[i])>config.max_seed_error_px:reason[i]='edit_bound';continue
        patch=_patch(a,p[i],config.patch_radius);old=_score(patch,_patch(b,z[i],config.patch_radius));new=_score(patch,_patch(b,q[n],config.patch_radius));scores[i]=[old,new,fb[n]]
        if new<config.min_ncc or new-old<config.min_ncc_gain:reason[i]='appearance_not_better';continue
        out[i]=q[n];accepted[i]=True;reason[i]='image_confirmed'
    return out,dict(accepted=accepted,candidate=candidate,scores=scores,reason=reason,predicted=seed.copy())

class ImageTrackRefiner:
    def __init__(self,loader,out,config=RefineConfig()):
        self.loader=loader;self.out=Path(out);self.config=config;self.images=OrderedDict();self.prediction=None;self.cache={};self.rows=[]
        self.summary=dict(candidates=0,accepted=0,raw_targets_mutated=False,revision_policy='first admitted GraphVIO factor frozen; refine only unseen observations',image_evidence='LK forward/backward + patch ZNCC improvement',config=asdict(config))
    def image(self,frame):
        if frame not in self.images:self.images[frame]=np.asarray(self.loader(frame))
        self.images.move_to_end(frame)
        while len(self.images)>self.config.image_cache_frames:self.images.popitem(last=False)
        return self.images[frame]
    def refine(self,anchor,raw,predicted,src,dst,pids,eligible,prediction):
        if prediction!=self.prediction:self.cache={};self.rows=[];self.prediction=prediction
        out=np.asarray(raw).copy();groups={}
        for k in range(len(out)):
            key=(int(pids[k]),int(dst[k]))
            if key in self.cache:out[k]=self.cache[key];continue
            if eligible[k] and src[k]!=dst[k]:groups.setdefault((int(src[k]),int(dst[k])),[]).append(k)
        for (i,j),ids in groups.items():
            ids=np.asarray(ids);new,info=refine_pair(self.image(i),self.image(j),anchor[ids],raw[ids],predicted[ids],self.config)
            for n,k in enumerate(ids):
                key=(int(pids[k]),j);self.cache[key]=new[n].copy();out[k]=new[n]
                self.rows.append(dict(point=key[0],source=i,target=j,raw=np.asarray(raw[k]).tolist(),predicted=info['predicted'][n].tolist(),candidate=info['candidate'][n].tolist(),accepted=bool(info['accepted'][n]),measurement=new[n].tolist(),scores=info['scores'][n].tolist(),reason=str(info['reason'][n])))
            self.summary['candidates']+=len(ids);self.summary['accepted']+=int(info['accepted'].sum())
        if groups and self.rows:
            self.out.mkdir(parents=True,exist_ok=True)
            # JSON uses null for unavailable diagnostics, never non-standard NaN.
            def clean(x):
                if isinstance(x,float) and not np.isfinite(x):return None
                if isinstance(x,list):return [clean(v) for v in x]
                if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
                return x
            (self.out/f'prediction-{int(prediction):06d}.json').write_text(json.dumps(clean(dict(schema='image-remeasurement.v1',prediction=int(prediction),observations=len(self.rows),reasons=dict(Counter(r['reason'] for r in self.rows)),accepted=[r for r in self.rows if r['accepted']])),allow_nan=False))
            (self.out/'latest-diagnostics.json').write_text(json.dumps(clean(self.rows),allow_nan=False))
            (self.out/'summary.json').write_text(json.dumps(self.summary,indent=2))
        return out

    def refine_tracks(self,slam,queries,tracks,visibility):
        import torch
        from types import SimpleNamespace
        T,Q=tracks.shape[1:3];active=len(slam.local_window);start=slam.n-active;end=slam.n
        if not 0<active<=T:raise ValueError('Invalid active/padded tracking window')
        # LEAP pads short startup videos to S frames before calling CT3. Those
        # repeats have no real timestamp/intrinsics and are sliced downstream.
        actual_tracks=tracks[:,:active];actual_visibility=visibility[:,:active]
        source=start+queries[0,:,0].long();slot=torch.arange(Q,device=tracks.device)%slam.M
        ii=source.repeat(active);jj=torch.arange(start,end,device=tracks.device).repeat_interleave(Q);kk=(source*slam.M+slot).repeat(active)
        visible=(actual_visibility[0]>.9)&(actual_visibility[0,queries[0,:,0].long(),torch.arange(Q,device=tracks.device)]>.9)[None,:]
        visible&=slam.frontend_query_valid[source,slot][None,:]
        weights=visible.reshape(1,-1,1).expand(-1,-1,2).to(tracks.dtype)
        patches=slam.patches_[:end].reshape(1,end*slam.M,3,slam.P,slam.P)
        measured=self.refine_ba(SimpleNamespace(data=slam.poses_[None,:end]),patches,slam.intrinsics_[None,:end],actual_tracks.reshape(1,active*Q,2),weights,ii,jj,kk,slam)
        output=tracks.clone();output[:,:active]=measured.reshape_as(actual_tracks)
        return output

    def refine_ba(self,poses,patches,K,targets,weights,ii,jj,kk,slam):
        import torch
        from joint_imu import camera_matrices_from_pose_data
        cpu=lambda x:x.detach().cpu().double().numpy()
        src,dst,pids=[cpu(x).astype(int) for x in (ii,jj,kk)];xy=cpu(targets[0]);intr=cpu(K[0]);mid=patches.shape[-1]//2;points=cpu(patches[0,:,:,mid,mid]);anchor=points[pids,:2];rho=points[pids,2]
        graph=getattr(slam,'graph_imu',None);gyro=(graph.gyro if graph is not None else slam.rotation_imu.gyro)
        eligible=np.isfinite(cpu(weights[0])).all(1)&(cpu(weights[0])>0).all(1)
        pred=np.full_like(xy,np.nan);total=int(max(src.max(),dst.max()))+1;Tcw,_=camera_matrices_from_pose_data(cpu(poses.data[0,:total]))
        # Joint mode uses accepted VI states and IMU propagation for new frames.
        cameras,valid=(graph.predicted_cameras(Tcw) if graph is not None else (None,None))
        for i,j in set(zip(src.tolist(),dst.tolist())):
            ids=np.flatnonzero((src==i)&(dst==j));T=np.eye(4)
            if graph is not None:
                eligible[ids]&=np.array([(int(pids[k]),j) not in graph.seen for k in ids])
                if not(valid[i] and valid[j]):continue
                T=cameras[j]@np.linalg.inv(cameras[i])
            else:
                R=gyro.relative(slam.rotation_imu.t[i],slam.rotation_imu.t[j])
                if R is None:continue
                T[:3,:3]=R  # rotation-only seed: intentionally no accelerometer translation
            pred[ids]=project_camera(T,anchor[ids],rho[ids],intr[i],intr[j])
        result=self.refine(anchor,xy,pred,src,dst,pids,eligible,int(getattr(slam,'frontend_prediction_frame',slam.counter)))
        if graph is not None:
            # Already-ingested factors retain exactly their accepted pixels,
            # even when CT3 revises its raw track in a later window.
            for k,key in enumerate(zip(pids.tolist(),dst.tolist())):
                if key in graph.measurements:result[k]=graph.measurements[key]
        return torch.as_tensor(result,device=targets.device,dtype=targets.dtype)[None]
