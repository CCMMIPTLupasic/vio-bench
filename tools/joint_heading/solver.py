"""Bounded raw-factor reference BA. Recomputed prefixes use original priors only.

No accelerometer or finished-pose measurement factors. The seed is initialization,
not an independent observation. Curvature is nominal and may be unavailable.
"""
import time
import numpy as np
from scipy import linalg,sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import pixel_covariance,initialize_points,marginal_covariance
from .gyro import Gyro,heading_residual,heading_noise_variance
from .bias_model import BiasLayout
from .metric_inertial import backproject_covariance,rotation_preintegration,rotation_residual


def robust(r,delta):
    a=np.abs(r)
    return np.sign(r)*np.sqrt(np.where(a<=delta,r*r,2*delta*a-delta**2))


def robust_block(r,delta):
    length=np.linalg.norm(r,axis=-1);scale=np.ones_like(length);nonzero=length>0
    scale[nonzero]=robust(length[nonzero],delta)/length[nonzero]
    return r*scale[...,None]


def select_points(frames,point_ids,frame_count,budget,min_support):
    """Deterministic temporal coverage before filling the remaining point budget.

    Adjacent-camera overlap is a conservative qualification for this reference,
    not a general characterization of graph connectivity or pose rank.
    """
    ids=np.unique(point_ids)
    observed=[np.unique(frames[point_ids==pid]) for pid in ids]
    eligible=[i for i,f in enumerate(observed) if len(f)>=2]
    ids=ids[eligible];observed=[observed[i] for i in eligible]
    cover=np.array([np.isin(np.arange(frame_count-1),f)&np.isin(np.arange(1,frame_count),f) for f in observed],int)
    if not len(ids):raise ValueError('Insufficient track coverage')
    counts=np.zeros(frame_count-1,int);selected=[];remaining=set(range(len(ids)))
    while remaining and len(selected)<budget:
        deficits=np.maximum(0,min_support-counts)
        best=max(sorted(remaining),key=lambda i:(int(cover[i]@deficits),len(observed[i]),-int(ids[i])))
        selected.append(best);remaining.remove(best);counts+=cover[best]
    if np.any(counts<min_support):
        raise ValueError('Insufficient adjacent-frame track coverage under max_points; increase budget or shorten prefix')
    return set(ids[selected].tolist())


def solve(packet,cfg,mode='bias',seed=None,*,pixel_regularizer='component_huber',confidence_free=False):
    if mode not in ('visual','fixed','bias','bias_gain'):raise ValueError('Unknown optimizer mode')
    if pixel_regularizer not in ('component_huber','track_l21'):raise ValueError('Unknown pixel regularizer')
    track_l21=pixel_regularizer=='track_l21'
    if type(confidence_free) is not bool:raise ValueError('Boolean confidence-free switch required')
    confidence_free=confidence_free or track_l21
    if track_l21 and cfg.visual_factor!='pixel_depth':raise ValueError('Track L21 requires pixel/depth factors')
    if confidence_free and (cfg.confidence_power!=0 or cfg.depth_confidence_power!=0 or cfg.confidence_min!=0):
        raise ValueError('Confidence-free solve requires confidence powers and threshold zero')
    started=time.perf_counter();p=packet;F=len(p.timestamps_s)
    if F<2 or F>cfg.max_frames:raise ValueError('Reference prefix frame bound exceeded')
    rows=[];Cs=[];depth_weights=[]
    for i,pid in enumerate(p.point_ids):
        c=float(p.confidence[i]);query=bool(p.is_query[i])
        if not query and np.isfinite(c) and c<cfg.confidence_min:continue
        C=pixel_covariance(p.data.get('pixel_covariance',None)[i] if 'pixel_covariance' in p.data else None,1. if confidence_free and not query else c,cfg.pixel_sigma,cfg.confidence_power,cfg.confidence_mode,query)
        if C is None:continue
        rows.append(i);Cs.append(C)
        depth_weights.append(1. if query or np.isnan(c) else c**cfg.depth_confidence_power)
    rows=np.asarray(rows,int)
    selected=select_points(p.obs_frame[rows],p.point_ids[rows],F,cfg.max_points,cfg.min_points)
    keep=np.array([pid in selected for pid in p.point_ids[rows]])
    rows=rows[keep];Cs=np.asarray(Cs)[keep];depth_weights=np.asarray(depth_weights)[keep]
    ids=sorted(set(p.point_ids[rows].tolist()));P=len(ids)
    if P<cfg.min_points:raise ValueError('Insufficient supported visual points')
    mapping={pid:i for i,pid in enumerate(ids)};obsid=np.array([mapping[x] for x in p.point_ids[rows]],int)
    frames=p.obs_frame[rows];uv=p.uv[rows];rho=p.rho[rows];precision=p.rho_precision[rows]*np.array(depth_weights)
    ambiguous=p.data.get('depth_ambiguous',np.zeros(len(p.uv),bool))[rows]
    precision=np.where(ambiguous,0,precision);depth=precision>0
    gradients=p.data.get('depth_gradient',np.zeros_like(p.uv))[rows]
    initial=initialize_points(p.seed_Twc,p.intrinsics,frames,p.point_ids[rows],uv,rho,precision,cfg.nominal_initial_depth_m)
    P0=np.array([initial[pid] for pid in ids]);pose_end=6*(F-1);point_end=pose_end+3*P
    estimate=mode in ('bias','bias_gain');gain_est=mode=='bias_gain'
    Rbc=np.asarray(p.metadata['T_body_camera'])[:3,:3];up=p.metadata['up_world'];forward=p.metadata['forward_body']
    axis=(p.seed_Twc[0,:3,:3]@Rbc.T).T@np.asarray(up)
    layout=BiasLayout(cfg,F,axis,times=p.timestamps_s,dynamics=p.data);B=layout.size if estimate else 0
    D=point_end+B+gain_est
    x0=np.zeros(D);lower=np.full(D,-np.inf);upper=np.full(D,np.inf)
    if estimate:
        lower[point_end:point_end+B]=layout.lower;upper[point_end:point_end+B]=layout.upper
    if gain_est:lower[-1]=-cfg.gain_bound-cfg.gain_prior_mean;upper[-1]=cfg.gain_bound-cfg.gain_prior_mean
    b0=np.asarray(cfg.bias_prior_mean,float)
    gyro=None;intervals=[]
    if mode!='visual':
        gyro=Gyro(p.gyro_timestamps_s,p.gyro_omega_rad_s,cfg.gyro_max_gap_s,cfg.imu_time_offset_s)
        for k in range(F-1):
            a,b=p.timestamps_s[k:k+2];dt,w,latest=gyro.samples(a,b)
            if cfg.gyro_factor=='so3':
                Q=np.eye(3)*cfg.gyro_noise_density**2
                if 'gyro_measurement_Q' in p.data:
                    starts=np.r_[a,gyro.times[(gyro.times>a)&(gyro.times<b)]]
                    Q=p.gyro_measurement_Q[np.searchsorted(gyro.times,starts,side='right')-1]
                _,cov=rotation_preintegration(dt,w,b0,b0,cfg.gain_prior_mean,Q)
                sigma=np.linalg.inv(np.linalg.cholesky(cov+np.eye(3)*cfg.rotation_floor_rad**2))
            else:
                mat,_=gyro.integrate(a,b,b0,cfg.gain_prior_mean)
                try:variance=heading_noise_variance(p.seed_Twc[k,:3,:3],mat,Rbc,up,forward,cfg.gyro_noise_density,cfg.rotation_floor_rad,b-a)
                except ValueError:continue # Input degeneracy only; factor membership is frozen.
                sigma=np.sqrt(variance)
            intervals.append((k,dt,w,sigma,latest))
    chol=np.linalg.cholesky(np.array(Cs));whitener=np.linalg.inv(chol)
    metric=np.zeros(len(rows),bool);metric_points=np.zeros((len(rows),3));metric_whiteners=np.zeros((len(rows),3,3))
    if cfg.visual_factor=='metric3d':
        for i in np.flatnonzero(depth):
            if 1/(np.sqrt(precision[i])*rho[i])>cfg.metric_max_relative_rho_sigma:continue
            measured,cov,_=backproject_covariance(p.intrinsics,uv[i],rho[i],Cs[i],1/precision[i],gradients[i])
            metric[i]=True;metric_points[i]=measured;metric_whiteners[i]=np.linalg.inv(np.linalg.cholesky(cov))
    drows=np.flatnonzero(depth);metric_depth=metric[drows]

    def decode(x):
        T=p.seed_Twc.copy();d=x[:pose_end].reshape(F-1,6)
        T[1:,:3,:3]=T[1:,:3,:3]@Rotation.from_rotvec(d[:,:3]).as_matrix();T[1:,:3,3]+=d[:,3:]
        points=P0+x[pose_end:point_end].reshape(P,3)
        bias=layout.decode(x[point_end:point_end+B]) if estimate else np.tile(b0,(F,1))
        gain=cfg.gain_prior_mean+(x[-1] if gain_est else 0)
        return T,points,bias,gain

    def residual(x,priors=True):
        T,points,bias,gain=decode(x)
        local=np.einsum('nji,nj->ni',T[frames,:3,:3],points[obsid]-T[frames,:3,3])
        z=np.maximum(local[:,2],cfg.z_min_m);pred=local[:,:2]/z[:,None]*np.diag(p.intrinsics)[:2]+p.intrinsics[:2,2]
        ru=pred-uv;pix=np.einsum('nij,nj->ni',whitener,ru)
        rd=(1/z[depth]-rho[depth]-np.sum(gradients[depth]*ru[depth],axis=1))*np.sqrt(precision[depth])
        barrier=np.maximum(0,cfg.z_min_m-local[:,2])/cfg.z_min_m
        raw_pix=pix
        pix=robust(pix,cfg.huber_sigma);rd=robust(rd,cfg.huber_sigma)
        if track_l21:
            target=~p.is_query[rows]
            pix[target]=robust_block(raw_pix[target],cfg.huber_sigma)
        if np.any(metric):
            mr=np.einsum('nij,nj->ni',metric_whiteners[metric],local[metric]-metric_points[metric]);mr=robust_block(mr,cfg.huber_sigma)
            pix[metric]=mr[:,:2];rd[metric_depth]=mr[:,2]
        pieces=[pix.ravel(),rd,barrier]
        for k,dt,w,sigma,_ in intervals:
            delta=np.eye(3)
            if cfg.gyro_factor=='so3':
                fraction=(np.cumsum(dt)-.5*dt)/np.sum(dt)
                bk=bias[k]+fraction[:,None]*(bias[k+1]-bias[k])
            else:bk=bias[k]
            for mat in Rotation.from_rotvec((w-bk)/(1+gain)*dt[:,None]).as_matrix():delta=delta@mat
            # Trial degeneracy is an explicit optimizer failure, never zero residual.
            if cfg.gyro_factor=='so3':
                gr=sigma@rotation_residual(T[k,:3,:3],T[k+1,:3,:3],delta,Rbc)
                pieces.append(robust_block(gr[None,:],cfg.huber_sigma).ravel())
            else:
                gr=heading_residual(T[k,:3,:3],T[k+1,:3,:3],delta,Rbc,up,forward)/sigma
                pieces.append(np.atleast_1d(robust(gr,cfg.huber_sigma)))
        if priors and estimate:
            pieces.append(np.einsum('ij,j->i',layout.prior,x[point_end:point_end+B],optimize=False)-layout.target)
        if priors and gain_est:pieces.append(np.atleast_1d((gain-cfg.gain_prior_mean)/cfg.gain_prior_sigma))
        return np.concatenate(pieces)

    # Exact structural sparsity, including source uncertainty through world points.
    ndata=len(residual(x0,False));nres=len(residual(x0));pattern=sparse.lil_matrix((nres,D),dtype=int)
    M=len(rows)
    for i,(frame,pid) in enumerate(zip(frames,obsid)):
        rr=[2*i,2*i+1,2*M+len(drows)+i]
        if depth[i]:rr.append(2*M+int(np.searchsorted(drows,i)))
        cols=list(range(pose_end+3*pid,pose_end+3*pid+3))
        if frame>0:cols+=list(range(6*(frame-1),6*frame))
        pattern[np.ix_(rr,cols)]=1
    start=2*M+len(drows)+M
    gyro_dim=3 if cfg.gyro_factor=='so3' else 1
    for j,(k,*_) in enumerate(intervals):
        cols=[]
        for f in (k,k+1):
            if f>0:cols+=list(range(6*(f-1),6*f))
        if estimate:cols+=(point_end+layout.columns(k)).tolist()
        if estimate and cfg.gyro_factor=='so3':cols+=(point_end+layout.columns(k+1)).tolist()
        if gain_est:cols+=[D-1]
        pattern[start+gyro_dim*j:start+gyro_dim*(j+1),cols]=1
    r=start+gyro_dim*len(intervals)
    if estimate:
        pattern[r:r+B,point_end:point_end+B]=(layout.prior!=0).astype(int);r+=B
    if gain_est:pattern[r,D-1]=1
    before=residual(x0);fit=least_squares(residual,x0,jac_sparsity=pattern.tocsr(),bounds=(lower,upper),x_scale='jac',max_nfev=cfg.max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7,
        tr_options={'atol':cfg.linear_tolerance,'btol':cfg.linear_tolerance,'maxiter':cfg.linear_max_iterations})
    T,points,bias,gain=decode(fit.x)
    track_correction=None
    if track_l21:
        from .track_error import profile_pixel_shift
        local=np.einsum('nji,nj->ni',T[frames,:3,:3],points[obsid]-T[frames,:3,3])
        z=np.maximum(local[:,2],cfg.z_min_m)
        pred=local[:,:2]/z[:,None]*np.diag(p.intrinsics)[:2]+p.intrinsics[:2,2]
        profiled=profile_pixel_shift(pred-uv,whitener,cfg.huber_sigma,is_query=p.is_query[rows])
        track_correction=dict(rows=rows.copy(),point_ids=p.point_ids[rows].copy(),obs_frame=frames.copy(),raw_uv=uv.copy(),
            delta_px=profiled['delta_px'],corrected_uv=uv+profiled['delta_px'],
            target_profiled_cost=profiled['profiled_cost'][~p.is_query[rows]],
            tracker_mutated=False,depth_resampled=False,scope=profiled['scope'])
    covariance,status=(marginal_covariance(fit.jac,np.arange(D),cfg.covariance_rcond) if D<=cfg.max_covariance_dimension else (None,'dimension_limit'))
    J=fit.jac.toarray() if sparse.issparse(fit.jac) else fit.jac
    common_size=layout.common_map.shape[1]
    calinfo=np.zeros((common_size+gain_est,)*2);calrank=0;gain_info=None
    if estimate and intervals:
        # Data-only tangent diagnostic for one common bias + optional gain.
        # It is not a claim that every RW bias node is independently observable.
        Jn=J[:ndata,:point_end]
        Jb=np.einsum('ij,jk->ik',J[:ndata,point_end:point_end+B],layout.common_map,optimize=False)
        if gain_est:Jb=np.column_stack([Jb,J[:ndata,-1]])
        scale=np.r_[np.full(common_size,cfg.bias_prior_sigma),[cfg.gain_prior_sigma] if gain_est else []]
        Jb=Jb*scale
        projected=Jb-linalg.blas.dgemm(1.,Jn,linalg.lstsq(Jn,Jb,cond=cfg.covariance_rcond)[0])
        calinfo=linalg.blas.dgemm(1.,projected,projected,trans_a=True);values=linalg.eigvalsh(calinfo)
        calrank=int(np.sum(values>max(cfg.min_calibration_information,values[-1]*1e-8)))
        if gain_est:
            cross=calinfo[:-1,-1];base=calinfo[:-1,:-1]
            gain_info=max(0.,float(calinfo[-1,-1]-cross@linalg.pinvh(base,rtol=cfg.covariance_rcond)@cross))
    hit_bounds=bool(np.any(fit.x-lower<1e-6)|np.any(upper-fit.x<1e-6))
    birth_missing=sum(not np.any((p.point_ids==pid)&p.is_query&(p.rho_precision>0)) for pid in ids)
    return dict(success=bool(fit.success and np.isfinite(fit.x).all()),message=fit.message,poses=T,points=points,point_ids=np.array(ids),bias=bias,gain=float(gain),
        objective_before=float(.5*np.einsum('i,i->',before,before,optimize=False)),objective_after=float(fit.cost),nfev=int(fit.nfev),
        optimality=float(fit.optimality),termination_status=int(fit.status),jacobian_evaluations=int(fit.njev or 0),used_points=P,used_observations=M,
        points_without_birth_depth=int(birth_missing),gyro_factors=len(intervals),nominal_confidence_rows=int(np.sum(~np.isfinite(p.confidence[rows])&~p.is_query[rows])),
        metric_3d_observations=int(metric.sum()),pixel_observations=int((~metric).sum()),gyro_residual_dimension=gyro_dim*len(intervals),
        visual_factor=cfg.visual_factor,gyro_factor=cfg.gyro_factor,
        gyro_noise_source='provided_measurement_density' if 'gyro_measurement_Q' in p.data and cfg.gyro_factor=='so3' else 'nominal_profile',
        bias_dynamics_source=p.metadata.get('bias_dynamics_provenance') if cfg.bias_model=='dynamics' else 'configured_'+cfg.bias_model,
        covariance=covariance,covariance_status=status,last_pose_indices=list(range(6*(F-2),6*(F-1))),calibration_start=point_end,pose_corrections=np.vstack([np.zeros((1,6)),fit.x[:pose_end].reshape(F-1,6)]),
        calibration_data_information=calinfo,calibration_data_rank=calrank,calibration_observability_scope='data-only common-bias tangent after pose/point elimination, not per-node RW observability',
        bias_parameter_count=B,bias_model=cfg.bias_model,bias_parameter_basis=layout.basis if estimate else np.zeros((F,3,0)),
        calibration_common_basis=layout.common_basis,gain_conditional_data_information=gain_info,
        bounds_reached=hit_bounds,max_gyro_time_used_s=max([r[-1] for r in intervals],default=None),CPU_s=time.perf_counter()-started,
        initial_prior_reused_as_original=True,posterior_recycled=False,mode=mode,
        pixel_regularizer=pixel_regularizer,confidence_free=confidence_free,track_correction=track_correction)
