"""Gyro-guided, cross-point epipolar prediction without depth or GT.

One uncertain rotation is shared by all training points. Its prior enters once;
held-out innovation uses the joint direction/rotation parameter covariance.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tools.joint_heading.geometry import marginal_covariance
from tools.joint_heading.metric_inertial import spd,rotation_preintegration
from tools.joint_heading.gyro import Gyro
from tools.joint_heading.solver import robust
from .multiview import skew


def gyro_relative(packet,cfg,source,target):
    t=packet.timestamps_s
    if not 0<=source<target<len(t):raise ValueError('Ordered gyro camera pair required')
    if packet.metadata.get('bias_prior_available_after_s',-np.inf)>t[-1]:return dict(available=False,reason='bias_prior_unavailable')
    stream=Gyro(packet.gyro_timestamps_s,packet.gyro_omega_rad_s,cfg.gyro_max_gap_s,cfg.imu_time_offset_s)
    a,b=t[source],t[target];dt,rates,latest=stream.samples(a,b);bias=np.asarray(cfg.bias_prior_mean);gain=cfg.gain_prior_mean
    Q=np.eye(3)*cfg.gyro_noise_density**2
    if 'gyro_measurement_Q' in packet.data:
        starts=np.r_[a,stream.times[(stream.times>a)&(stream.times<b)]];Q=packet.gyro_measurement_Q[np.searchsorted(stream.times,starts,side='right')-1]
    delta,P=rotation_preintegration(dt,rates,bias,bias,gain,Q);J=[];eps=1e-6
    for direction in np.eye(4):
        plus,_=stream.integrate(a,b,bias+direction[:3]*eps,gain+direction[3]*eps)
        minus,_=stream.integrate(a,b,bias-direction[:3]*eps,gain-direction[3]*eps)
        J.append((Rotation.from_matrix(delta.T@plus).as_rotvec()-Rotation.from_matrix(delta.T@minus).as_rotvec())/(2*eps))
    J=np.array(J).T;cal=np.diag([cfg.bias_prior_sigma**2]*3+[cfg.gain_prior_sigma**2])
    P=P+J@cal@J.T+np.eye(3)*cfg.rotation_floor_rad**2;Rbc=np.asarray(packet.metadata['T_body_camera'])[:3,:3]
    return dict(available=True,rotation=Rbc.T@delta.T@Rbc,covariance=Rbc.T@P@Rbc,
        max_gyro_time_used_s=latest,scope='constant body bias over pair with original bias/gain prior uncertainty')


def pixel_terms(K,uvs,uvt,t,R,Cs,Ct):
    inv=np.linalg.inv(K);xs=np.c_[uvs,np.ones(len(uvs))]@inv.T;xt=np.c_[uvt,np.ones(len(uvt))]@inv.T
    E=skew(t)@R;y=np.einsum('ij,nj->ni',R,xs)
    r=np.einsum('ni,ij,nj->n',xt,E,xs)
    gs=xt@E@inv[:,:2];gt=np.einsum('ij,nj->ni',E,xs)@inv[:,:2]
    variance=np.einsum('ni,nij,nj->n',gs,Cs,gs)+np.einsum('ni,nij,nj->n',gt,Ct,gt)
    Jr=np.array([-x@skew(t)@skew(v) for x,v in zip(xt,y)])
    return r,np.maximum(variance,1e-18),Jr


def fit_epipolar(K,source_uv,target_uv,rotation,rotation_covariance,*,pixel_sigma=1.5,
    source_covariances=None,target_covariances=None,point_ids=None,seed=0,max_trials=64,
    min_points=12,threshold=3.,min_parallax_rad=.002,max_direction_sigma=.5,max_nfev=60):
    K=np.asarray(K,float);uvs=np.asarray(source_uv,float);uvt=np.asarray(target_uv,float);R0=np.asarray(rotation,float);n=len(uvs)
    if uvs.shape!=(n,2) or uvt.shape!=(n,2) or K.shape!=(3,3) or R0.shape!=(3,3) or not np.isfinite(np.r_[uvs.ravel(),uvt.ravel(),K.ravel(),R0.ravel()]).all():raise ValueError('Finite matched pixels and rotation required')
    if point_ids is not None and (np.asarray(point_ids).shape!=(n,) or len(np.unique(point_ids))!=n):raise ValueError('Training point IDs must be unique')
    Cg=spd(rotation_covariance,(3,3),'common gyro rotation covariance');Cs=np.tile(np.eye(2)*pixel_sigma**2,(n,1,1)) if source_covariances is None else np.asarray(source_covariances)
    Ct=np.tile(np.eye(2)*pixel_sigma**2,(n,1,1)) if target_covariances is None else np.asarray(target_covariances)
    spd(Cs,(n,2,2),'source pixel covariance');spd(Ct,(n,2,2),'target pixel covariance')
    if n<min_points:return dict(available=False,reason='insufficient_other_points')
    inverse=np.linalg.inv(K);xs=np.c_[uvs,np.ones(n)]@inverse.T;xt=np.c_[uvt,np.ones(n)]@inverse.T
    rotated=np.einsum('ij,nj->ni',R0,xs);normals=np.cross(xt,rotated);rng=np.random.default_rng(seed);best=None
    for _ in range(max_trials):
        i,j=rng.choice(n,2,replace=False);direction=np.cross(normals[i],normals[j]);norm=np.linalg.norm(direction)
        if norm<1e-12:continue
        direction/=norm;r,v,Jr=pixel_terms(K,uvs,uvt,direction,R0,Cs,Ct);v=v+np.einsum('ni,ij,nj->n',Jr,Cg,Jr);chi=r*r/v
        inliers=chi<=threshold**2;cost=float(np.minimum(chi,threshold**2).sum())
        if best is None or (int(inliers.sum()),-cost)>best[:2]:best=(int(inliers.sum()),-cost,direction,inliers)
    if best is None or best[0]<min_points:return dict(available=False,reason='no_epipolar_consensus')
    t0=best[2];accepted=best[3];axis=np.eye(3)[np.argmin(np.abs(t0))];b=np.cross(t0,axis);b/=np.linalg.norm(b);B=np.column_stack([b,np.cross(t0,b)])
    def decode(parameters):
        t=t0+B@parameters[:2];t/=np.linalg.norm(t);return t,Rotation.from_rotvec(parameters[2:]).as_matrix()@R0
    _,variance,_=pixel_terms(K,uvs[accepted],uvt[accepted],t0,R0,Cs[accepted],Ct[accepted]);sigma=np.sqrt(variance);W=np.linalg.inv(np.linalg.cholesky(Cg))
    def residual(parameters):
        t,R=decode(parameters);r,_,_=pixel_terms(K,uvs[accepted],uvt[accepted],t,R,Cs[accepted],Ct[accepted])
        return np.r_[robust(r/sigma,3.),W@parameters[2:]]
    fit=least_squares(residual,np.zeros(5),max_nfev=max_nfev,x_scale='jac')
    if not fit.success:return dict(available=False,reason='epipolar_fit_budget')
    if np.linalg.norm(fit.x[2:])>.5:return dict(available=False,reason='rotation_correction_outside_local_model')
    t,R=decode(fit.x);y=np.einsum('ij,nj->ni',R,xs);y/=np.linalg.norm(y,axis=1)[:,None];u=xt/np.linalg.norm(xt,axis=1)[:,None]
    parallax=float(np.median(np.arcsin(np.clip(np.linalg.norm(np.cross(y[accepted],u[accepted]),axis=1),0,1))))
    # Use the actual accepted measurement uncertainty; rejected outliers must
    # not manufacture parallax, nor may nominal sigma hide broad input covariances.
    angular_sigma=np.sqrt(np.linalg.eigvalsh(Cs[accepted]+Ct[accepted])[:,-1])/min(K[0,0],K[1,1])
    required=max(min_parallax_rad,2*float(np.median(angular_sigma))+2*np.sqrt(np.linalg.eigvalsh(Cg).max()))
    if parallax<required:return dict(available=False,reason='insufficient_parallax',parallax_rad=parallax,required_parallax_rad=required)
    C,status=marginal_covariance(fit.jac,np.arange(5))
    if C is None:return dict(available=False,reason='singular_epipolar_information')
    eps=1e-6;Jt=np.column_stack([(decode(fit.x+np.eye(5)[j]*eps)[0]-decode(fit.x-np.eye(5)[j]*eps)[0])/(2*eps) for j in range(5)])
    direction_sigma=float(np.sqrt(max(0.,np.linalg.eigvalsh(Jt@C@Jt.T).max())))
    if direction_sigma>max_direction_sigma:return dict(available=False,reason='weak_translation_direction',direction_sigma_rad=direction_sigma)
    return dict(available=True,reason='other_point_epipolar_prediction',K=K,rotation0=R0,t0=t0,basis=B,parameters=fit.x,
        covariance=C,pixel_sigma=pixel_sigma,training_points=n,inliers=int(accepted.sum()),parallax_rad=parallax,
        direction_sigma_rad=direction_sigma,covariance_scope='joint common-rotation/direction local GN; not calibrated')


def score_epipolar(model,source_uv,target_uv,source_covariance=None,target_covariance=None):
    if not model['available']:return dict(available=False,reason=model['reason'])
    s=np.asarray(source_uv,float).reshape(1,2);v=np.asarray(target_uv,float).reshape(1,2);K=model['K'];inv=np.linalg.inv(K)
    Cs=np.eye(2)*model['pixel_sigma']**2 if source_covariance is None else np.asarray(source_covariance)
    Ct=np.eye(2)*model['pixel_sigma']**2 if target_covariance is None else np.asarray(target_covariance)
    spd(Cs,(2,2),'source covariance');spd(Ct,(2,2),'target covariance')
    def decode(p):
        t=model['t0']+model['basis']@p[:2];t/=np.linalg.norm(t);return t,Rotation.from_rotvec(p[2:]).as_matrix()@model['rotation0']
    def raw(p):
        t,R=decode(p);return pixel_terms(K,s,v,t,R,Cs[None],Ct[None])[0][0]
    p=model['parameters'];t,R=decode(p);residual,var,_=pixel_terms(K,s,v,t,R,Cs[None],Ct[None]);eps=1e-6
    J=np.array([(raw(p+axis*eps)-raw(p-axis*eps))/(2*eps) for axis in np.eye(5)])
    variance=float(var[0]+J@model['covariance']@J);F=inv.T@skew(t)@R@inv;line=F@np.r_[s[0],1.];normal=np.linalg.norm(line[:2])
    if normal<=1e-12:return dict(available=False,reason='degenerate_epipolar_line')
    return dict(available=True,reason='heldout_epipolar_innovation',normalized_squared_error=float(residual[0]**2/variance),
        variance=variance,line=line/normal,sigma_px=float(np.sqrt(variance)/normal),
        correction_proposal=-residual[0]*line[:2]/normal**2)
