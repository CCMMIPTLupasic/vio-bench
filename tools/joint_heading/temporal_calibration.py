"""Scalar planar calibration diagnostic, NOT raw-factor or full VIO fusion.

Each call refits one prefix from original priors. Observation variances/quality
are supplied assumptions. Shared visual angular drift is an explicit nuisance:
it must not be averaged as if it were independent per-frame pixel noise.
"""
import numpy as np
from scipy import linalg


def conditional_information(H,index):
    other=[j for j in range(len(H)) if j!=index]
    if not other:return max(0.,float(H[index,index]))
    cross=H[index,other];base=H[np.ix_(other,other)]
    return max(0.,float(H[index,index]-cross@linalg.pinvh(base,rtol=1e-10)@cross))


def calibrate(times,visual_increment,gyro_increment,variance,*,quality=None,
              prior_mean=(0.,0.),prior_sigma=(.003,.05),visual_drift_sigma=0.,
              estimate_gain=True,information_floor=1.,memory_s=None,
              bias_bound=.1,gain_bound=.2):
    t=np.asarray(times,float);v=np.asarray(visual_increment,float);g=np.asarray(gyro_increment,float);var=np.asarray(variance,float)
    n=len(v);q=np.ones(n) if quality is None else np.asarray(quality,float)
    if n<1 or t.shape!=(n+1,) or g.shape!=(n,) or var.shape!=(n,) or q.shape!=(n,) or not np.isfinite(np.r_[t,v,g,var,q]).all():raise ValueError('Finite equal-shaped interval observations required')
    if np.any(np.diff(t)<=0) or np.any(var<=0) or np.any((q<0)|(q>1)):raise ValueError('Invalid times/variance/quality')
    mean=np.asarray(prior_mean,float);sig=np.asarray(prior_sigma,float)
    if mean.shape!=(2,) or sig.shape!=(2,) or not np.isfinite(np.r_[mean,sig,visual_drift_sigma,information_floor]).all() or np.any(sig<=0) or visual_drift_sigma<0 or information_floor<0:raise ValueError('Invalid calibration priors or information floor')
    if memory_s is not None and (not np.isfinite(memory_s) or memory_s<=0):raise ValueError('Positive memory span required')
    if not np.isfinite([bias_bound,gain_bound]).all() or bias_bound<=0 or not 0<gain_bound<.9 or abs(mean[0])>=bias_bound or abs(mean[1])>=gain_bound:raise ValueError('Physical prior/bounds mismatch')
    active=q>0
    if memory_s is not None:active&=t[:-1]>=t[-1]-memory_s-1e-9
    dt=np.diff(t);columns=[dt];names=['bias'];m=[mean[0]];sigma=[sig[0]]
    y=g-v
    if estimate_gain:columns.append(v);names.append('gain');m.append(mean[1]);sigma.append(sig[1])
    else:y=y-mean[1]*v
    if visual_drift_sigma>0:columns.append(-dt);names.append('visual_drift');m.append(0.);sigma.append(visual_drift_sigma)
    X=np.column_stack(columns)[active];y=y[active];w=np.sqrt(q[active]/var[active]);m=np.array(m);sigma=np.array(sigma)
    Z=X*sigma*w[:,None];residual=(y-np.einsum('ij,j->i',X,m,optimize=False))*w
    H=np.einsum('ni,nj->ij',Z,Z,optimize=False);rhs=np.einsum('ni,n->i',Z,residual,optimize=False)
    values,Q=linalg.eigh(H);valid=values>max(information_floor,max(0.,values[-1])*1e-10,1e-12)
    selected=Q[:,valid];lam=values[valid]
    delta=selected@((selected.T@rhs)/(1+lam))
    normalized_cov=np.eye(len(m))-np.einsum('ik,k,jk->ij',selected,lam/(1+lam),selected,optimize=False)
    covariance=normalized_cov*np.outer(sigma,sigma)
    bias_info=conditional_information(H,0)
    gain_info=conditional_information(H,names.index('gain')) if estimate_gain else None
    posterior=m+sigma*delta
    bounded=bool(abs(posterior[0])<bias_bound and (not estimate_gain or abs(posterior[names.index('gain')])<gain_bound))
    certified_floor=max(1.,information_floor)
    return dict(parameter_names=names,posterior_mean=posterior,posterior_covariance=.5*(covariance+covariance.T),
        prior_normalized_data_information=H,data_eigenvalues=values,retained_modes=int(valid.sum()),
        bias_conditional_information=bias_info,gain_conditional_information=gain_info,
        physical_bias_identifiable=bool(bounded and visual_drift_sigma==0 and bias_info>certified_floor),
        gain_releasable=bool(bounded and estimate_gain and gain_info>certified_floor),
        within_physical_bounds=bounded,point_estimate_constrained=False,
        used_intervals=int(active.sum()),posterior_recycled=False,
        scope='conditional scalar calibration diagnostic; not full joint pose/point covariance',
        uncertainty_assumption='independent supplied interval noise plus optional shared constant visual drift')
