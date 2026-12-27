"""CPU batch loose pose graph: visual relative poses + IMU gravity direction.

No accelerometer velocity, no GT, no corrected pixel measurements. Translations
are analytically profiled out of a chain. Optional chassis-plane factors use an
explicit nominated frame, origin-offset uncertainty, and robust soft penalties.
Archived BA pose covariance is nominal/correlated, not statistically calibrated.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve

@dataclass(frozen=True)
class LooseConfig:
    gyro_accel_tau_s:float=2.
    force_norm_tolerance:float=.6
    gyro_correction_limit_rad_s:float=.7
    max_imu_gap_s:float=.03
    gravity_sigma_rad:float=np.deg2rad(5.)
    gravity_correlation_s:float=1.
    visual_rotation_density:float=.015
    visual_translation_density:float=.03
    nhc_displacement_density:float=.05
    origin_uncertainty_m:float=.5
    robust_k:float=2.5
    max_iterations:int=35
    max_step_rad:float=np.deg2rad(10.)
    def __post_init__(self):
        for k,v in asdict(self).items():
            if not np.isfinite(v) or v<=0:raise ValueError('Invalid positive config '+k)

def hats(a):
    a=np.asarray(a,float);out=np.zeros(a.shape[:-1]+(3,3));x,y,z=np.moveaxis(a,-1,0)
    out[...,0,1]=-z;out[...,0,2]=y;out[...,1,0]=z;out[...,1,2]=-x;out[...,2,0]=-y;out[...,2,1]=x;return out

def jr_inv(e):
    theta=np.linalg.norm(e,axis=-1);A=np.full(theta.shape,1/12.);ok=theta>1e-5;t=theta[ok];A[ok]=(1-.5*t/np.tan(.5*t))/(t*t);H=hats(e)
    return np.eye(3)+.5*H+A[...,None,None]*(H@H)

def unit(a):
    a=np.asarray(a,float);norm=np.linalg.norm(a,axis=-1,keepdims=True)
    if not np.isfinite(a).all() or (norm<1e-10).any():raise ValueError('Invalid direction')
    return a/norm

def gravity_directions(imu,camera_times,config=LooseConfig(),gyro_bias=None,accel_bias=None,time_offset_s=0.):
    """Causal gyro rotation + gently corrected normalized specific force.

    Norm/rate gates do not prove stationarity. First sample is a nominal up seed,
    not a verified stationary interval; gaps produce zero-trust observations.
    """
    data=np.asarray(imu,float);ct=np.asarray(camera_times,float);t=data[:,0]/1e9+time_offset_s;w=data[:,1:4]-np.zeros(3)if gyro_bias is None else data[:,1:4]-gyro_bias;force=data[:,4:7]-np.zeros(3)if accel_bias is None else data[:,4:7]-accel_bias
    if data.ndim!=2 or data.shape[1]!=7 or len(data)<2 or not np.isfinite(data).all() or (np.diff(t)<=0).any():raise ValueError('Invalid SI IMU timeline')
    norm=np.linalg.norm(force,axis=1)
    if not 5<np.median(norm)<15:raise ValueError('Specific force not in SI gravity range')
    confidence=np.exp(-((norm-9.80665)/config.force_norm_tolerance)**2)/(1+(np.linalg.norm(w,axis=1)/config.gyro_correction_limit_rad_s)**4)
    up=np.zeros_like(force);up[0]=unit(force[0]);last_gap=-np.inf
    for i,dt in enumerate(np.diff(t),1):
        if dt>config.max_imu_gap_s:
            up[i]=unit(force[i]);last_gap=t[i];confidence[i]=0;continue
        predicted=Rotation.from_rotvec(-.5*(w[i-1]+w[i])*dt).apply(up[i-1]);alpha=(1-np.exp(-dt/config.gyro_accel_tau_s))*confidence[i]
        up[i]=unit((1-alpha)*predicted+alpha*unit(force[i]))
        if t[i]-last_gap<config.gyro_accel_tau_s:confidence[i]=0
    good=(ct>=t[0])&(ct<=t[-1]);idx=np.clip(np.searchsorted(t,ct,side='right'),1,len(t)-1);good&=(t[idx]-t[idx-1])<=config.max_imu_gap_s
    left=np.clip(np.searchsorted(t,ct,side='right')-1,0,len(t)-1);elapsed=np.maximum(0,ct-t[left])
    directions=unit(Rotation.from_rotvec(-w[left]*elapsed[:,None]).apply(up[left]));trust=confidence[left].copy();trust[~good]=0
    rates=w[left].copy()
    return directions,trust,rates,dict(first_up_seed='first finite force sample; stationarity not verified',velocity_integrated=False,valid_camera_gravity=int(np.sum(trust>0)),uncovered_camera_frames=int(np.sum(~good)),nominal_confidence=True)

def robust(norm,k):
    return np.where(norm<=k,.5*norm**2,k*(norm-.5*k))

def rotation_terms(R,Q,up,world_up,sigma_r,weight_u):
    E=np.swapaxes(Q,1,2)@np.swapaxes(R[:-1],1,2)@R[1:];e=Rotation.from_matrix(E).as_rotvec()
    rv=e/sigma_r[:,None];ru=(np.einsum('nij,nj->ni',R,up)-world_up)*weight_u[:,None]
    Ji=-jr_inv(-e)@np.swapaxes(Q,1,2)/sigma_r[:,None,None];Jj=jr_inv(e)/sigma_r[:,None,None];Ju=-R@hats(up)*weight_u[:,None,None]
    return rv,ru,Ji,Jj,Ju

def solve_rotations(Rvis,t,up,trust,config=LooseConfig()):
    R=np.asarray(Rvis,float).copy();t=np.asarray(t,float);dt=np.diff(t);N=len(t)
    if N<2 or R.shape!=(N,3,3) or np.asarray(up).shape!=(N,3) or (dt<=0).any():raise ValueError('Invalid pose graph')
    ids=np.flatnonzero(np.asarray(trust)>0)
    if not len(ids):return R,dict(status='no_gravity',trace=[],world_up=None)
    anchor=int(ids[0]);g=unit(Rvis[anchor]@up[anchor]);Q=np.swapaxes(Rvis[:-1],1,2)@Rvis[1:];sigma_r=config.visual_rotation_density*np.sqrt(dt);wu=np.sqrt(np.asarray(trust)*np.r_[dt[0],dt]/config.gravity_correlation_s)/config.gravity_sigma_rad
    def terms(X):return rotation_terms(X,Q,up,g,sigma_r,wu)
    def cost(X):
        rv,ru,*_=terms(X);return float(np.sum(robust(np.linalg.norm(rv,axis=1),config.robust_k))+np.sum(robust(np.linalg.norm(ru,axis=1),config.robust_k)))
    trace=[];damping=1e-6;before=cost(R)
    for iteration in range(config.max_iterations):
        rv,ru,Ji,Jj,Ju=terms(R);wr=np.sqrt(np.minimum(1,config.robust_k/np.maximum(np.linalg.norm(rv,axis=1),1e-12)));wg=np.sqrt(np.minimum(1,config.robust_k/np.maximum(np.linalg.norm(ru,axis=1),1e-12)))
        rv=rv*wr[:,None];ru=ru*wg[:,None];Ji=Ji*wr[:,None,None];Jj=Jj*wr[:,None,None];Ju=Ju*wg[:,None,None]
        rr=[];cc=[];vv=[]
        for block,row0,col0 in [(Ji[1:],np.arange(1,N-1)*3,np.arange(0,N-2)*3),(Jj,np.arange(N-1)*3,np.arange(N-1)*3),(Ju[1:],3*(N-1)+np.arange(1,N)*3,np.arange(N-1)*3)]:
            rr.append((row0[:,None,None]+np.arange(3)[None,:,None]+np.zeros((len(row0),1,3),int)).ravel());cc.append((col0[:,None,None]+np.arange(3)[None,None,:]+np.zeros((len(col0),3,1),int)).ravel());vv.append(block.ravel())
        J=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(3*(2*N-1),3*(N-1))).tocsr();res=np.r_[rv.ravel(),ru.ravel()];H=(J.T@J).tocsc();grad=J.T@res;step=spsolve(H+sparse.diags(damping*np.maximum(H.diagonal(),1.)),-grad).reshape(-1,3)
        if not np.isfinite(step).all():raise FloatingPointError('Nonfinite loose graph step')
        mx=float(np.max(np.linalg.norm(step,axis=1)));step*=min(1,config.max_step_rad/max(mx,1e-12));accepted=False
        for alpha in [1.,.5,.25,.125,.0625,.03125]:
            trial=R.copy();trial[1:]=R[1:]@Rotation.from_rotvec(step*alpha).as_matrix();after=cost(trial)
            if np.isfinite(after) and after<=before+1e-10:
                accepted=True;break
        trace.append(dict(iteration=iteration,cost_before=before,cost_after=after,accepted=accepted,max_step_deg=float(np.rad2deg(np.max(np.linalg.norm(step*alpha,axis=1))))))
        if not accepted:
            damping*=10
            if damping>1e3:break
            continue
        gain=before-after;R=trial;before=after;damping=max(1e-10,damping*.3)
        if gain<1e-8*max(1.,before)and np.max(np.linalg.norm(step*alpha,axis=1))<1e-5:break
    return R,dict(status='done',trace=trace,world_up=g.tolist(),initial_cost=trace[0]['cost_before']if trace else before,final_cost=before,first_pose_fixed=True,gravity_seed_camera_index=anchor)

def profile_translation(dvis,dt,R_imu_chassis,rates,config=LooseConfig()):
    """Closed-form/IRLS Schur elimination of independent chain translations.

    Both visual and NHC residuals use displacement in current IMU axes. This
    makes the profiled NHC cost independent of world pose orientation. Absolute
    speed magnitude is never obtained from the accelerometer.
    """
    R=np.asarray(R_imu_chassis,float)
    if R.shape!=(3,3)or not np.allclose(R.T@R,np.eye(3),atol=1e-6)or np.linalg.det(R)<.999:raise ValueError('Explicit right-handed chassis axes required')
    body=np.asarray(dvis)@R;original=body.copy();sigma_t=config.visual_translation_density*np.sqrt(dt);sigma_c=np.sqrt(config.nhc_displacement_density**2+(config.origin_uncertainty_m*np.linalg.norm(rates[:-1],axis=1))**2)*np.sqrt(dt)
    for _ in range(12):
        r=body[:,1:]/sigma_c[:,None];weight=np.minimum(1.,config.robust_k/np.maximum(np.linalg.norm(r,axis=1),1e-12));shrink=1/(1+weight*sigma_t**2/sigma_c**2);body[:,1:]=original[:,1:]*shrink[:,None]
    dv=body@R.T;rv=(dv-dvis)/sigma_t[:,None];rc=body[:,1:]/sigma_c[:,None];cost=float(.5*np.sum(rv**2)+np.sum(robust(np.linalg.norm(rc,axis=1),config.robust_k)))
    return dv,dict(profiled_cost=cost,median_lateral_vertical_shrink=float(np.median(shrink)),origin_uncertainty_m=config.origin_uncertainty_m,forward_component_preserved=True)

def fuse(t,pvis,Rvis,up,trust,rates,config=LooseConfig(),R_imu_chassis=None):
    R,summary=solve_rotations(Rvis,t,up,trust,config);dvis=np.einsum('nij,nj->ni',np.swapaxes(Rvis[:-1],1,2),np.diff(pvis,axis=0));steps=dvis.copy()
    if R_imu_chassis is not None:steps,summary['chassis']=profile_translation(dvis,np.diff(t),R_imu_chassis,rates,config)
    positions=np.vstack([pvis[0],pvis[0]+np.cumsum(np.einsum('nij,nj->ni',R[:-1],steps),axis=0)])
    summary['accelerometer_velocity_used']=False;summary['batch_chain_translation_elimination']=True
    return positions,R,summary
