"""One shared uncertain log-scale in the stereo BA normal equations.

Stereo residual is sqrt(w_raw)*(exp(ell)*rho-rho_raw), with one ell shared
by all active priors. Its Gaussian prior is (ell-mean)/sigma. A shared scalar
retains correlated calibration uncertainty; independent depth downweighting
would incorrectly make repeated points infinitely confident about scale.
"""
import math
import os,json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve


def stereo_linearization(rho,raw_prior,raw_weight,ell,mean,sigma):
    rho=np.asarray(rho,dtype=float);prior=np.asarray(raw_prior,dtype=float);weight=np.asarray(raw_weight,dtype=float)
    if rho.ndim!=1 or prior.shape!=rho.shape or weight.shape!=rho.shape:
        raise ValueError('Depth arrays must have equal one-dimensional shape')
    if not all(np.isfinite(a).all() for a in (rho,prior,weight)) or np.any(weight<0):raise ValueError('Invalid depth prior arrays')
    if not all(math.isfinite(v) for v in (ell,mean,sigma)) or sigma<=0 or abs(ell)>math.log(2)+1e-8:raise ValueError('Invalid log-scale state/prior')
    target=prior*math.exp(-ell);dw=weight*math.exp(2*ell);delta=target-rho
    cross=dw*rho
    return dict(target=target,depth_weight=dw,depth_rhs=dw*delta,cross=cross,
                scale_H=float(np.sum(dw*rho*rho)+1/sigma**2),
                scale_rhs=float(np.sum(dw*rho*delta)+(mean-ell)/sigma**2))


def solve_reduced(S,y,E,Q,depth_rhs,cross,scale_H,scale_rhs,ep=100.,lm=1e-4,diagnostics=None,scale_step_bounds=None):
    """Eliminate depths, solve poses+ell jointly, then recover depths.

    S,y already include depth diagonals/right-hand side and their Schur
    elimination, but not the shared scalar. E is pose-depth coupling.
    Matches the existing pose regularization; scalar gets a tiny ridge only.
    """
    S=np.asarray(S,float);y=np.asarray(y,float).reshape(-1);E=np.asarray(E,float);Q=np.asarray(Q,float).reshape(-1)
    w=np.asarray(depth_rhs,float).reshape(-1);F=np.asarray(cross,float).reshape(-1)
    n=len(y);m=len(Q)
    if S.shape!=(n,n) or E.shape!=(n,m) or w.shape!=(m,) or F.shape!=(m,) or n%6:raise ValueError('Shared-scale normal shape mismatch')
    if not all(np.isfinite(v).all() for v in (S,y,E,Q,w,F)) or np.any(Q<=0):raise ValueError('Invalid normal system')
    coupling=-E@(Q*F);Hq=float(scale_H-np.dot(F*Q,F));bq=float(scale_rhs-np.dot(F*Q,w))
    H=np.zeros((n+1,n+1));H[:n,:n]=S;H[:n,n]=coupling;H[n,:n]=coupling;H[n,n]=Hq
    regularizer=ep+lm*np.diag(S);H[np.arange(n),np.arange(n)]+=regularizer;H[-1,-1]+=1e-9
    rhs=np.r_[y,bq];symmetric=.5*(H+H.T);effective_H=symmetric
    try:
        step=cho_solve(cho_factor(symmetric,lower=True),rhs)
    except np.linalg.LinAlgError:
        # GPU normal blocks arrive in fp32. Diagnose before stabilizing: tiny
        # negative normalized eigenvalues can be Schur cancellation, while a
        # materially indefinite normal system must fail rather than be hidden.
        scale=np.sqrt(np.maximum(np.abs(np.diag(symmetric)),1.))
        normalized=symmetric/scale[:,None]/scale[None,:]
        eigen=np.linalg.eigvalsh(normalized);minimum=float(eigen[0])
        ridge=max(1e-9,-minimum+1e-8)
        record=dict(normalized_min_eigenvalue=minimum,normalized_ridge=ridge,dimension=len(rhs),materially_indefinite=minimum < -1e-3)
        folder=os.environ.get('VIO_SOFT_SCALE_DEBUG_DIR')
        if folder:
            path=Path(folder);path.mkdir(parents=True,exist_ok=True)
            target=path/'soft_scale_first_nonPD.npz'
            if not target.exists():np.savez_compressed(target,H=symmetric,rhs=rhs,normalizing_scale=scale,eigenvalues=eigen,ridge=ridge)
            with (path/'soft_scale_damping.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        if diagnostics is not None:diagnostics.update(record)
        if record['materially_indefinite']:
            raise np.linalg.LinAlgError(f'Materially indefinite shared normal system, normalized min eigenvalue {minimum}')
        stabilized=normalized+np.eye(len(rhs))*ridge
        step=cho_solve(cho_factor(stabilized,lower=True),rhs/scale)/scale
        effective_H=symmetric+np.diag(scale*scale*ridge)
    if scale_step_bounds is not None:
        lo,hi=scale_step_bounds
        if not math.isfinite(lo) or not math.isfinite(hi) or lo>hi:raise ValueError('Invalid scale step bounds')
        constrained=float(np.clip(step[-1],lo,hi))
        if constrained!=step[-1]:
            # Exact active-set solve of this one-dimensional box-constrained
            # quadratic. A scale bound must NOT freeze unrelated pose/depth
            # updates, as scaling the entire joint step to zero would do.
            step[-1]=constrained
            if n:step[:n]=cho_solve(cho_factor(effective_H[:n,:n],lower=True),rhs[:n]-effective_H[:n,n]*constrained)
    if not np.isfinite(step).all():raise FloatingPointError('Nonfinite shared scale solve')
    dz=Q*(w-E.T@step[:n]-F*step[-1])
    return step[:n],dz,float(step[-1])


def torch_scale_step(S,y,E,Q,w,rho,raw_prior,raw_weight,ell,mean,sigma,ep,rebuild_snapshot=None):
    """CPU shared-scalar solve bridge, analogous to existing joint_imu bridge.

    Opt-in cached-replay path only; never called in the legacy default. Runtime
    GPU execution requires separate authorization. CPU torch tests suffice to
    validate tensor layout, not full VO quality or runtime performance.
    """
    import torch
    cpu=lambda a:a.detach().cpu().double().numpy()
    n=int(S.shape[1]);m=int(Q.numel());SS=cpu(S[0].permute(0,2,1,3).reshape(6*n,6*n))
    yy=cpu(y[0].reshape(6*n));EE=cpu(E[0].permute(0,2,1,3).reshape(6*n,m))
    q=stereo_linearization(cpu(rho),cpu(raw_prior),cpu(raw_weight),ell,mean,sigma)
    info={};failure=None
    try:
        dx,dz,de=solve_reduced(SS,yy,EE,cpu(Q).reshape(-1),cpu(w).reshape(-1),q['cross'],q['scale_H'],q['scale_rhs'],ep,diagnostics=info,
            scale_step_bounds=(-math.log(2)-ell,math.log(2)-ell))
    except np.linalg.LinAlgError as error:
        failure=error
    if failure is not None or info:
        if rebuild_snapshot is None:
            if failure is not None:raise failure
        else:
            # Reassemble from the SAME raw Jacobians/weights in fp64. Casting
            # an already subtracted fp32 Schur matrix cannot undo cancellation.
            snapshot=rebuild_snapshot()
            folder=os.environ.get('VIO_SOFT_SCALE_DEBUG_DIR')
            if folder:
                target=Path(folder)/'soft_scale_fp64_rebuild_snapshot.npz'
                if not target.exists():np.savez_compressed(target,**snapshot)
            rebuilt=replay_snapshot(snapshot,ell,mean,sigma,scale_step_bounds=(-math.log(2)-ell,math.log(2)-ell))
            dx=rebuilt['delta_pose'].reshape(-1);dz=rebuilt['delta_depth'];de=rebuilt['delta_log_scale']
            if folder:
                with (Path(folder)/'soft_scale_fp64_rebuild.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(frame=int(snapshot.get('frame',-1)),succeeded=True,original_failure=str(failure),original_diagnostics=info))+'\n')
    return (torch.as_tensor(dx,device=S.device,dtype=S.dtype).reshape(1,n,1,6,1),
            torch.as_tensor(dz,device=Q.device,dtype=Q.dtype).reshape_as(Q),ell+de)


def replay_snapshot(snapshot,ell,mean,sigma,scale_step_bounds=None):
    from ba_audit import normal_system
    s=dict(snapshot);s['depth_prior_weight']=np.zeros_like(s['depth_prior_weight']);s['adaptive_scale']=False
    q=normal_system(s);rho=np.asarray(s['point_uvrho'])[:,2]
    f=stereo_linearization(rho,np.asarray(snapshot['depth_prior']),np.asarray(snapshot['depth_prior_weight']),ell,mean,sigma)
    C=q['C']+f['depth_weight'];w=q['z']+f['depth_rhs'];Q=1/C;S=q['H']-(q['E']*Q)@q['E'].T;y=q['g']-q['E']@(Q*w)
    dx,dz,de=solve_reduced(S,y,q['E'],Q,w,f['cross'],f['scale_H'],f['scale_rhs'],float(s['ep']),float(s.get('lm',1e-4)),scale_step_bounds=scale_step_bounds)
    return dict(delta_pose=dx.reshape(q['n'],6),delta_depth=dz,delta_log_scale=de)
