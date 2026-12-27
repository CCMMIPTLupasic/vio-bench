"""Opt-in gyro + registered-source-Z consistency weights for raw image tracks.

No trajectory/pose pseudo-measurements, model calls or accelerometer integration.
R_ji maps camera-i vectors into camera-j. The fitted t_ji is used ONLY to
weight observed correspondences; visual/depth BA still estimates all poses.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GeometryConfig:
    pixel_sigma_px: float = 1.5
    rotation_sigma_rad: float = .01
    robust_radius: float = 3.
    min_weight: float = .05
    min_inliers: int = 12
    min_fraction: float = .6
    min_grid_cells: int = 4
    max_condition: float = 1e5
    trials: int = 64
    seed: int = 0

    def __post_init__(self):
        vals=list(asdict(self).values())
        if (not np.isfinite(vals).all() or self.pixel_sigma_px<=0 or self.rotation_sigma_rad<=0
                or self.robust_radius<=0 or not 0<self.min_weight<=1
                or not 0<self.min_fraction<=1 or self.max_condition<=1
                or self.min_inliers<3 or not 1<=self.min_grid_cells<=16 or self.trials<1
                or self.seed<0
                or any(int(v)!=v for v in (self.min_inliers,self.min_grid_cells,self.trials,self.seed))):
            raise ValueError('Invalid gyro-track geometry configuration')


class CameraGyro:
    """Causal piecewise-constant gyro integration; unavailable intervals stay so.

    Explicit bias only, never the mean of an unverified initial motion segment.
    imu_times + time_offset_s are expressed on the camera clock.
    """
    def __init__(self,times,rates,T_imu_cam,*,bias_rad_s,time_offset_s,max_gap_s):
        times=np.asarray(times,float);w=np.asarray(rates,float)
        T=np.asarray(T_imu_cam,float);bias=np.asarray(bias_rad_s,float)
        if (times.ndim!=1 or len(times)<2 or w.shape!=(len(times),3) or bias.shape!=(3,)
                or not np.isfinite(times).all() or not np.isfinite(w).all() or not np.isfinite(bias).all()
                or np.any(np.diff(times)<=0) or not np.isfinite([time_offset_s,max_gap_s]).all() or max_gap_s<=0
                or T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1],atol=1e-7)
                or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
                or not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-5)):
            raise ValueError('Invalid gyro stream, explicit bias/timing or camera-to-IMU transform')
        self.origin=float(times[0]+time_offset_s)
        self.t=times-times[0];self.w=w-bias;self.R_ic=T[:3,:3];self.max_gap=max_gap_s
        increments=Rotation.from_rotvec(self.w[:-1]*np.diff(self.t)[:,None])
        q=np.zeros((len(times),4));q[0,3]=1.;r=Rotation.identity()
        for i,d in enumerate(increments,1):r=r*d;q[i]=r.as_quat()
        self.rotations=Rotation.from_quat(q)
        self.parameters=dict(T_imu_cam=T.tolist(),gyro_bias_rad_s=bias.tolist(),
                             time_offset_s=float(time_offset_s),max_gap_s=float(max_gap_s),
                             integration='causal zero-order hold; camera_j_from_camera_i',accelerometer_used=False)

    def _at(self,t):
        i=min(int(np.searchsorted(self.t,t,side='right')-1),len(self.t)-1)
        return self.rotations[i]*Rotation.from_rotvec((t-self.t[i])*self.w[i])

    def relative(self,start,end):
        if not np.isfinite([start,end]).all():raise ValueError('Nonfinite camera time')
        if start==end:return np.eye(3)
        reverse=end<start
        a,b=sorted([start-self.origin,end-self.origin])
        if a<0 or b>self.t[-1]:return None
        first=max(0,int(np.searchsorted(self.t,a,side='right')-1))
        last=min(len(self.t)-1,int(np.searchsorted(self.t,b,side='left')))
        if np.any(np.diff(self.t[first:last+1])>self.max_gap*(1+1e-9)):return None
        # W<-I poses; camera-i -> camera-j requires inverse relative rotation.
        R=self.R_ic.T@(self._at(b).inv()*self._at(a)).as_matrix()@self.R_ic
        return R.T if reverse else R

    def coverage(self,times):
        good=sum(self.relative(a,b) is not None for a,b in zip(times[:-1],times[1:]))
        return dict(intervals=max(len(times)-1,0),available=int(good),
                    unavailable=max(len(times)-1,0)-int(good),partial_coverage_fallback=True)


def read_config(path,imu_csv):
    payload=json.loads(Path(path).read_text())
    if (payload.get('schema')!='vio-bench.gyro-track.v1' or payload.get('gyro_units')!='rad/s'
            or payload.get('timestamp_units')!='ns'):
        raise ValueError('Expected gyro-track.v1, gyro rad/s and timestamp ns')
    for key in ('T_imu_cam','gyro_bias_rad_s','time_offset_s','max_gap_s','geometry'):
        if key not in payload:raise ValueError('Explicit gyro-track config required: '+key)
    config=GeometryConfig(**payload['geometry'])
    imu=np.loadtxt(imu_csv,delimiter=',',comments='#',ndmin=2)
    if imu.shape[1]<4:raise ValueError('Expected timestamp_ns,wx,wy,wz gyro columns')
    gyro=CameraGyro(imu[:,0]/1e9,imu[:,1:4],payload['T_imu_cam'],
        bias_rad_s=payload['gyro_bias_rad_s'],time_offset_s=payload['time_offset_s'],max_gap_s=payload['max_gap_s'])
    payload=dict(payload,config_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                 imu_sha256=hashlib.sha256(Path(imu_csv).read_bytes()).hexdigest(),
                 effective_geometry=asdict(config),accelerometer_used=False)
    return gyro,config,payload


def rays(xy,K):
    fx,fy,cx,cy=K
    return np.c_[(xy[:,0]-cx)/fx,(xy[:,1]-cy)/fy,np.ones(len(xy))]


def _project(points,K):
    z=points[:,2];positive=np.isfinite(points).all(1)&(z>1e-4)
    safe=np.where(positive,z,1.)
    return points[:,:2]/safe[:,None]*K[:2]+K[2:],positive


def _residuals(rotated,translation,source_ray,depth_sigma,target_xy,K,config):
    X=rotated+translation;projected,valid=_project(X,K)
    z=np.where(valid,X[:,2],1.);J=np.zeros((len(X),2,3))
    J[:,0,0]=K[0]/z;J[:,1,1]=K[1]/z
    J[:,0,2]=-K[0]*X[:,0]/z**2;J[:,1,2]=-K[1]*X[:,1]/z**2
    # Per-coordinate variance: pixels + source Z + small-angle gyro rotation.
    z_derivative=np.einsum('nij,nj->ni',J,source_ray)
    rotation_derivative=np.cross(rotated[:,None,:],J)
    variance=(config.pixel_sigma_px**2+z_derivative**2*depth_sigma[:,None]**2
              +config.rotation_sigma_rad**2*np.sum(rotation_derivative**2,axis=-1))
    d=np.sqrt(np.sum((projected-target_xy)**2/variance,axis=1));d[~valid]=np.inf
    return d,variance,J,valid


def _linear_translation(rotated,bearings,ids,max_condition):
    unit=bearings[ids]/np.linalg.norm(bearings[ids],axis=1)[:,None]
    A=np.eye(3)[None]-unit[:,:,None]*unit[:,None,:]
    H=A.sum(0)
    if np.linalg.cond(H)>max_condition:return None
    return np.linalg.solve(H,-np.einsum('nij,nj->i',A,rotated[ids]))


def translation_weights(source_xy,target_xy,rho,precision,valid,R,K_source,K_target,shape,config):
    """Robust shared metric translation; no source Z -> neutral weight 1.

    Fit ONLY genuine, unique source-point observations (dedup at caller).
    Reject unobservable/unsupported motion models by returning all ones.
    """
    p=np.asarray(source_xy,float);q=np.asarray(target_xy,float)
    rho=np.asarray(rho,float);precision=np.asarray(precision,float);valid=np.asarray(valid,bool)
    n=len(p);weights=np.ones(n);report=dict(ok=False,reason='too_few_metric_tracks',candidates=0,inliers=0)
    Ks=np.asarray(K_source,float);Kt=np.asarray(K_target,float);R=np.asarray(R,float)
    if (p.shape!=(n,2) or q.shape!=(n,2) or rho.shape!=(n,) or precision.shape!=(n,) or valid.shape!=(n,)
            or Ks.shape!=(4,) or Kt.shape!=(4,) or not np.isfinite([Ks,Kt]).all()
            or np.any(Ks[:2]<=0) or np.any(Kt[:2]<=0) or R.shape!=(3,3)
            or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(R),1.,atol=1e-5)):
        raise ValueError('Invalid gyro-track geometry inputs')
    height,width=shape
    good=(valid&np.isfinite(p).all(1)&np.isfinite(q).all(1)&np.isfinite(rho)&np.isfinite(precision)
          &(rho>0)&(precision>0)&(p[:,0]>=0)&(p[:,0]<width)&(p[:,1]>=0)&(p[:,1]<height)
          &(q[:,0]>=0)&(q[:,0]<width)&(q[:,1]>=0)&(q[:,1]<height))
    slots=np.flatnonzero(good);report['candidates']=len(slots)
    if len(slots)<config.min_inliers:return weights,report
    p=p[slots];q=q[slots];rho=rho[slots];precision=precision[slots]
    source_ray=rays(p,Ks)@R.T;rotated=source_ray/rho[:,None]
    depth_sigma=1/(np.sqrt(precision)*rho**2);bearing=rays(q,Kt)
    rng=np.random.default_rng(config.seed)
    best=None;best_score=(-1,-np.inf)
    hypotheses=[np.arange(len(slots))]+[rng.choice(len(slots),2,replace=False) for _ in range(config.trials)]
    for ids in hypotheses:
        t=_linear_translation(rotated,bearing,ids,config.max_condition)
        if t is None:continue
        residual,*_=_residuals(rotated,t,source_ray,depth_sigma,q,Kt,config)
        inside=residual<=config.robust_radius
        score=(int(inside.sum()),-float(np.minimum(residual,config.robust_radius).sum()))
        if score>best_score:best_score=score;best=t
    if best is None:report['reason']='degenerate_bearings';return weights,report
    initial_residual,*_=_residuals(rotated,best,source_ray,depth_sigma,q,Kt,config)
    clipped=np.minimum(initial_residual,config.robust_radius)
    report['initial_clipped_cost']=float(clipped.dot(clipped))
    # Refine the translation using image residuals and propagated variances.
    for _ in range(5):
        residual,var,J,positive=_residuals(rotated,best,source_ray,depth_sigma,q,Kt,config)
        keep=positive&(residual<=config.robust_radius)
        if keep.sum()<config.min_inliers:break
        projected,_=_project(rotated+best,Kt)
        w=1/var[keep];Ji=J[keep]
        H=np.einsum('nki,nk,nkj->ij',Ji,w,Ji)
        if np.linalg.cond(H)>config.max_condition:report['reason']='degenerate_translation';return weights,report
        b=np.einsum('nki,nk,nk->i',Ji,w,q[keep]-projected[keep])
        step=np.linalg.solve(H,b)
        # Accept only a non-increasing clipped normalized-residual objective.
        # A noisy/poor initialization must not turn refinement into a runaway.
        cost=float(np.minimum(residual,config.robust_radius).dot(np.minimum(residual,config.robust_radius)))
        accepted=False
        for alpha in (1.,.5,.25,.125,.0625):
            trial=best+alpha*step
            trial_residual,*_=_residuals(rotated,trial,source_ray,depth_sigma,q,Kt,config)
            trial_cost=float(np.minimum(trial_residual,config.robust_radius).dot(np.minimum(trial_residual,config.robust_radius)))
            if trial_cost<=cost+1e-12:
                best=trial;accepted=True;break
        if not accepted or np.linalg.norm(alpha*step)<1e-8:break
    residual,var,J,positive=_residuals(rotated,best,source_ray,depth_sigma,q,Kt,config)
    clipped=np.minimum(residual,config.robust_radius)
    report['final_clipped_cost']=float(clipped.dot(clipped))
    keep=positive&(residual<=config.robust_radius);report['inliers']=int(keep.sum())
    if keep.sum()<config.min_inliers or keep.mean()<config.min_fraction:
        report['reason']='no_consensus';return weights,report
    grid=lambda xy:len(np.unique(np.floor(xy/[width,height]*4).astype(int),axis=0))
    cells=min(grid(p[keep]),grid(q[keep]));report['grid_cells']=cells
    if cells<config.min_grid_cells:report['reason']='poor_spatial_support';return weights,report
    H=np.einsum('nki,nk,nkj->ij',J[keep],1/var[keep],J[keep])
    condition=float(np.linalg.cond(H));report['condition']=condition
    if condition>config.max_condition:report['reason']='degenerate_translation';return weights,report
    scaled=np.maximum(residual/config.robust_radius,1.)
    weights[slots]=np.maximum(config.min_weight,1/scaled**2)
    report.update(ok=True,reason='gyro_depth_consensus',translation_ji_m=best.tolist(),
                  median_normalized_residual=float(np.median(residual[keep])),
                  downweighted=int(np.sum(weights<1.)))
    return weights,report


class GyroTrackFilter:
    """Once-per-prediction raw-track weighting; sorted GPU lookup inside BA."""
    def __init__(self,gyro,timestamps,intrinsics,shape,sample_depth,patches_per_frame,*,config,out=None,dump=False):
        self.gyro=gyro;self.times=np.asarray(timestamps,float);self.K=np.asarray(intrinsics,float)
        if (self.times.ndim!=1 or len(self.times)<2 or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times)<=0) or patches_per_frame<1 or int(patches_per_frame)!=patches_per_frame):
            raise ValueError('Invalid camera timeline or patch count')
        if self.K.shape==(4,):self.K=np.tile(self.K,(len(self.times),1))
        if (self.K.shape!=(len(self.times),4) or not np.isfinite(self.K).all() or np.any(self.K[:,:2]<=0)
                or len(shape)!=2 or any(int(x)!=x or x<=0 for x in shape)):
            raise ValueError('Expected per-camera intrinsics and image shape')
        self.shape=shape;self.sample_depth=sample_depth;self.M=patches_per_frame;self.config=config
        self.out=Path(out) if out is not None else None;self.dump=dump
        self.entries={};self._tensor_cache=None;self.latest=None
        self.summary=dict(predictions=0,pairs=0,accepted_pairs=0,downweighted_observations=0,reasons={})

    def update(self,queries,tracks,visibility,*,start,prediction,query_valid):
        q=np.asarray(queries);tracks=np.asarray(tracks);visibility=np.asarray(visibility)
        if q.ndim==3:q=q[0]
        if tracks.ndim==4:tracks=tracks[0]
        if visibility.ndim==3:visibility=visibility[0]
        T,Q,_=tracks.shape;valid=np.asarray(query_valid,bool)
        if (q.shape!=(Q,3) or visibility.shape!=(T,Q) or valid.shape!=(Q,)
                or not np.isfinite(q).all() or not np.isfinite(tracks).all()
                or not np.isfinite(visibility).all() or not 0<=start<=len(self.times)-T
                or np.any(q[:,0]!=np.rint(q[:,0])) or np.any((q[:,0]<0)|(q[:,0]>=T))):
            raise ValueError('Invalid raw window/query identity for gyro-track filter')
        source=start+q[:,0].astype(int);points=source*self.M+np.arange(Q)%self.M
        if len(np.unique(points))!=Q:raise ValueError('Duplicate source-frame/slot identity')
        rho,precision,has_depth=self.sample_depth(source,q[:,1:])
        reasons=Counter();accepted=0;downweighted=0;new_keys=[];new_weights=[]
        anchor_visible=visibility[q[:,0].astype(int),np.arange(Q)]>.9
        for src in np.unique(source):
            ids=np.flatnonzero(source==src)
            for target in range(start,start+T):
                weights=np.ones(len(ids))
                if target==src:continue
                R=self.gyro.relative(self.times[src],self.times[target])
                if R is None:report=dict(ok=False,reason='gyro_unavailable')
                else:
                    available=has_depth[ids]&valid[ids]&anchor_visible[ids]&(visibility[target-start,ids]>.9)
                    weights,report=translation_weights(q[ids,1:],tracks[target-start,ids],rho[ids],precision[ids],
                        available,R,self.K[src],self.K[target],self.shape,self.config)
                reasons[report['reason']]+=1;accepted+=int(report['ok']);downweighted+=int(np.sum(weights<1.))
                keys=points[ids]*len(self.times)+target
                new_keys.extend(keys.tolist());new_weights.extend(weights.tolist())
        # Keep a bounded history for BA edges outside the newest CT3 window.
        cutoff=max(0,start-64)
        self.entries={k:w for k,w in self.entries.items() if k//len(self.times)//self.M>=cutoff}
        self.entries.update(zip(new_keys,new_weights));self._tensor_cache=None
        self.latest=dict(prediction=int(prediction),window_start=int(start),pairs=sum(reasons.values()),
                         accepted_pairs=accepted,downweighted=downweighted,reasons=dict(reasons),
                         retained_observations=len(self.entries))
        self.summary['predictions']+=1;self.summary['pairs']+=sum(reasons.values())
        self.summary['accepted_pairs']+=accepted;self.summary['downweighted_observations']+=downweighted
        totals=Counter(self.summary['reasons']);totals.update(reasons);self.summary['reasons']=dict(totals)
        if self.out is not None:
            self.out.mkdir(parents=True,exist_ok=True)
            with (self.out/'gyro_track_updates.jsonl').open('a') as f:f.write(json.dumps(self.latest)+'\n')
            (self.out/'gyro_track_summary.json').write_text(json.dumps(self.summary,indent=2)+'\n')
            if self.dump:
                folder=self.out/'gyro_track_weights';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/f'frame_{prediction:06d}.npz',keys=np.asarray(new_keys,np.int64),
                                    weights=np.asarray(new_weights),timeline_length=len(self.times),M=self.M)

    def weights(self,point_ids,target_frames):
        import torch
        if self._tensor_cache is None or self._tensor_cache[0].device!=point_ids.device:
            keys=np.array(sorted(self.entries),np.int64)
            values=np.array([self.entries[k] for k in keys],np.float32)
            self._tensor_cache=(torch.as_tensor(keys,device=point_ids.device),torch.as_tensor(values,device=point_ids.device))
        keys,values=self._tensor_cache
        if not len(keys):return torch.ones_like(point_ids,dtype=torch.float32)
        wanted=point_ids*len(self.times)+target_frames;at=torch.searchsorted(keys,wanted).clamp(max=len(keys)-1)
        return torch.where(keys[at]==wanted,values[at],torch.ones_like(values[at]))
