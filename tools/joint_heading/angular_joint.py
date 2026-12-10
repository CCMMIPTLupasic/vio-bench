"""Joint latent-heading MAP with gyro bias, visual drift and noisy visual angles.

Heading-level research model; no accelerometer dynamics or raw pixel BA. Explicit
measurement modes distinguish pose-heading noise from independent increment noise.
All covariance is local/conditional on supplied sensor and drift-process models.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse,optimize
from scipy.sparse.linalg import splu,lsmr


@dataclass(frozen=True)
class AngularConfig:
    bias_mean: float=0.
    bias_sigma: float=.003
    bias_walk: float=.0003
    bias_block_s: float=5.
    bias_bound: float=.1
    visual_drift_sigma: object=.003
    visual_drift_walk: float=.001
    drift_block_s: float=5.
    estimate_gain: bool=True
    gain_mean: float=0.
    gain_sigma: float=.05
    gain_bound: float=.2
    student_t_df: object=None
    max_irls: int=12
    irls_tolerance: float=1e-4
    gain_tolerance: float=1e-5
    covariance_points: int=24
    gain_information: bool=False

    def __post_init__(self):
        for name,value in vars(self).items():
            if name in ('estimate_gain','gain_information'):
                if type(value) is not bool:raise ValueError('Boolean '+name+' required')
            elif value is not None:
                if isinstance(value,bool) or not np.isfinite(value):raise ValueError('Finite '+name+' required')
                if name not in ('bias_mean','gain_mean') and value<=0:raise ValueError('Positive '+name+' required')
        if abs(self.bias_mean)>=self.bias_bound or abs(self.gain_mean)>=self.gain_bound or self.gain_bound>=.9:raise ValueError('Physical prior/bounds mismatch')
        if self.student_t_df is not None and self.student_t_df<=2:raise ValueError('Student-t df must exceed2')
        if type(self.max_irls) is not int or not 1<=self.max_irls<=100 or type(self.covariance_points) is not int or not 1<=self.covariance_points<=128:raise ValueError('Bounded iteration/covariance budget required')


def interval_blocks(times,block_s):
    """Exact overlap durations, including an interval crossing a block boundary."""
    t=np.asarray(times)-times[0];B=max(1,int(np.ceil(t[-1]/block_s)))
    if B>512:raise ValueError('Calibration block budget exceeded')
    rows=[];cols=[];data=[]
    for i,(a,b) in enumerate(zip(t[:-1],t[1:])):
        for j in range(int(np.floor(a/block_s)),min(B,int(np.ceil(b/block_s)))):
            duration=min(b,(j+1)*block_s)-max(a,j*block_s)
            if duration>1e-12:rows.append(i);cols.append(j);data.append(duration)
    return sparse.csr_matrix((data,(rows,cols)),shape=(len(t)-1,B))


def walk_prior(count,sigma,walk,block_s):
    A=sparse.lil_matrix((count,count));A[0,0]=1/sigma
    for j in range(1,count):A[j,j]=1/(walk*np.sqrt(block_s));A[j,j-1]=-A[j,j]
    return A.tocsr()


def scaled_factor(A):
    scale=np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    if np.any(~np.isfinite(scale)) or np.any(scale<=0):raise ValueError('Insufficient angular support')
    Z=A@sparse.diags(1/scale)
    try:lu=splu((Z.T@Z).tocsc())
    except RuntimeError as error:raise ValueError('Singular undamped angular information') from error
    return scale,Z,lu


def fit_angular(times,visual,gyro,visual_sigma,gyro_sigma,cfg,*,visual_mode,
                visual_quality=None,gyro_quality=None):
    t=np.asarray(times,float);v=np.asarray(visual,float);g=np.asarray(gyro,float);n=len(v)
    if not 2<=len(t)<=4097 or t.shape!=(n+1,) or g.shape!=(n,) or not np.isfinite(np.r_[t,v,g]).all() or np.any(np.diff(t)<=0):raise ValueError('Finite increasing angular observations required')
    if visual_mode not in ('increment','heading'):raise ValueError('Explicit visual measurement mode required')
    def vector(value,label,quality=False):
        x=np.broadcast_to(np.asarray(value,float),(n,)).copy()
        if not np.isfinite(x).all() or np.any(x<0 if quality else x<=0) or (quality and np.any(x>1)):raise ValueError('Invalid '+label)
        return x
    sv=vector(visual_sigma,'visual sigma');sg=vector(gyro_sigma,'gyro sigma')
    qv=vector(1. if visual_quality is None else visual_quality,'visual quality',True)
    qg=vector(1. if gyro_quality is None else gyro_quality,'gyro quality',True)
    if not np.any(qv>0) and not np.any(qg>0):raise ValueError('Insufficient angular support')
    D=sparse.diags([np.ones(n),-np.ones(n-1)],[0,-1],shape=(n,n),format='csr')
    B=interval_blocks(t,cfg.bias_block_s);nb=B.shape[1]
    V=interval_blocks(t,cfg.drift_block_s) if cfg.visual_drift_sigma is not None else sparse.csr_matrix((n,0));nv=V.shape[1]
    M=n+nb+nv;zero_b=sparse.csr_matrix((n,nb));zero_v=sparse.csr_matrix((n,nv))
    Vpose=D if visual_mode=='increment' else sparse.eye(n,format='csr')
    Vdrift=V if visual_mode=='increment' or not nv else sparse.csr_matrix(np.cumsum(V.toarray(),axis=0))
    Av=sparse.hstack([Vpose,zero_b,Vdrift],format='csr')
    Pb=walk_prior(nb,cfg.bias_sigma,cfg.bias_walk,cfg.bias_block_s)
    P=sparse.hstack([sparse.csr_matrix((nb,n)),Pb,sparse.csr_matrix((nb,nv))],format='csr')
    yp=np.zeros(nb+nv);yp[0]=cfg.bias_mean/cfg.bias_sigma
    if nv:
        Pv=walk_prior(nv,cfg.visual_drift_sigma,cfg.visual_drift_walk,cfg.drift_block_s)
        P=sparse.vstack([P,sparse.hstack([sparse.csr_matrix((nv,n+nb)),Pv])],format='csr')
    base_v=np.sqrt(qv)/sv;base_g=np.sqrt(qg)/sg;wv=np.ones(n);wg=np.ones(n)
    costs=[];profile_evaluations=0;converged=False
    def matrices(k,iv,ig):
        Ag=sparse.hstack([(1+k)*D,B,zero_v],format='csr')
        return sparse.vstack([Av.multiply((base_v*np.sqrt(iv))[:,None]),Ag.multiply((base_g*np.sqrt(ig))[:,None]),P],format='csr'),Ag
    for iteration in range(cfg.max_irls):
        y=np.r_[v*base_v*np.sqrt(wv),g*base_g*np.sqrt(wg),yp];cache={}
        def profile(k):
            k=float(k)
            if k not in cache:
                A,_=matrices(k,wv,wg);scale,Z,lu=scaled_factor(A);x=lu.solve(np.asarray(Z.T@y).ravel())/scale
                residual=np.asarray(A@x).ravel()-y
                cost=.5*float(np.einsum('i,i->',residual,residual))+.5*((k-cfg.gain_mean)/cfg.gain_sigma)**2
                cache[k]=(cost,x)
            return cache[k][0]
        if cfg.estimate_gain:
            # The errors-in-variables profile need not be unimodal. Inspect both
            # endpoints and refine every coarse-grid basin, including the prior.
            grid=np.unique(np.r_[np.linspace(-cfg.gain_bound,cfg.gain_bound,9),cfg.gain_mean])
            values=[profile(z) for z in grid];candidates=[(values[0],grid[0],True),(values[-1],grid[-1],True)]
            for j in range(1,len(grid)-1):
                if values[j]<=values[j-1] and values[j]<=values[j+1]:
                    fit=optimize.minimize_scalar(profile,bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':cfg.gain_tolerance,'maxiter':60})
                    candidates.append((profile(fit.x),float(fit.x),bool(fit.success)))
            _,k,profile_ok=min(candidates,key=lambda row:row[0])
        else:k=cfg.gain_mean;profile_ok=True
        profile(k);profile_evaluations+=len(cache);x=cache[k][1];A,Ag=matrices(k,wv,wg)
        rv=(Av@x-v)*base_v;rg=(Ag@x-g)*base_g;rp=P@x-yp
        if cfg.student_t_df is None:
            wv_new=np.ones(n);wg_new=np.ones(n);cost=cache[k][0]
        else:
            nu=cfg.student_t_df;wv_new=(nu+1)/(nu+rv**2);wg_new=(nu+1)/(nu+rg**2)
            cost=.5*(nu+1)*float(np.log1p(rv**2/nu).sum()+np.log1p(rg**2/nu).sum())+.5*float(np.einsum('i,i->',rp,rp))+.5*((k-cfg.gain_mean)/cfg.gain_sigma)**2
        costs.append(cost)
        change=max(np.max(np.abs(wv_new-wv)),np.max(np.abs(wg_new-wg)))
        wv,wg=wv_new,wg_new
        if cfg.student_t_df is None or change<cfg.irls_tolerance:
            converged=profile_ok;break
    A,_=matrices(k,wv,wg);J=A
    if cfg.estimate_gain:
        jk=np.r_[np.zeros(n),(D@x[:n])*base_g*np.sqrt(wg),np.zeros(nb+nv)]
        J=sparse.vstack([sparse.hstack([A,sparse.csr_matrix(jk[:,None])]),sparse.csr_matrix(([1/cfg.gain_sigma],([0],[M])),shape=(1,M+1))],format='csr')
    scale,Z,lu=scaled_factor(J)
    pose_ids=np.array([n-1]) if cfg.covariance_points==1 else np.unique(np.linspace(0,n-1,min(n,cfg.covariance_points),dtype=int))
    ids=np.r_[pose_ids,np.arange(n,J.shape[1])];E=np.zeros((J.shape[1],len(ids)));E[ids,np.arange(len(ids))]=1
    C=lu.solve(E)[ids,:]/np.outer(scale[ids],scale[ids]);C=.5*(C+C.T)
    if not np.isfinite(C).all() or np.any(np.diag(C)<=0):raise ValueError('Invalid undamped angular covariance')
    gain_info=None
    if cfg.estimate_gain and cfg.gain_information:
        data=A[:2*n];norm=np.sqrt(np.asarray(data.multiply(data).sum(0)).ravel());keep=norm>0;data=data[:,keep]@sparse.diags(1/norm[keep])
        target=jk[:2*n]*cfg.gain_sigma;solution=lsmr(data,target,atol=1e-10,btol=1e-10,maxiter=3000)
        residual=target-data@solution[0];gain_info=float(np.einsum('i,i->',residual,residual))
    bounded=bool(np.all(np.abs(x[n:n+nb])<cfg.bias_bound) and abs(k)<cfg.gain_bound-2*cfg.gain_tolerance)
    return dict(success=bool(converged and np.isfinite(x).all()),within_physical_bounds=bounded,heading=np.r_[0.,x[:n]],bias=x[n:n+nb],visual_drift=x[n+nb:],gain=k,
        objective=float(costs[-1]),objective_history=costs,irls_iterations=iteration+1,profile_evaluations=profile_evaluations,
        covariance=C,covariance_indices=ids,heading_covariance_frames=pose_ids+1,heading_end_sigma=float(np.sqrt(C[np.flatnonzero(ids==n-1)[0],np.flatnonzero(ids==n-1)[0]])),
        gain_data_information=gain_info,visual_drift_bias_ambiguous=bool(nv),visual_robust_weights=wv,gyro_robust_weights=wg,
        scope='joint latent scalar heading, not full raw BA/VIO',covariance_scope='undamped joint Gauss-Newton approximation, frozen IRLS weights when robust; conditional on supplied models, not calibrated posterior coverage',visual_mode=visual_mode)
