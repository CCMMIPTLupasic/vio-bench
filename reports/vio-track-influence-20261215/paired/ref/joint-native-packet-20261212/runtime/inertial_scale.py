"""CPU visual-inertial scale alignment diagnostic, with no GT inputs.

Eliminate velocities from adjacent preintegrated position constraints. Keep
visual rotations fixed. Camera-to-IMU translation stays in metres when scale
changes; gravity and a constant accelerometer bias are nuisance variables.
This offline scale fit is not a full visual-inertial estimator.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

GRAVITY=9.80665


def constraints(times,camera_positions,body_rotations,t_body_camera,imu,interval):
    origin=float(times[0]);times=np.asarray(times)-origin
    imu=np.asarray(imu).copy()
    imu[:,0]-=origin
    rotation=Slerp(times,Rotation.from_quat(body_rotations))
    lo=max(times[0],imu[0,0]);hi=min(times[-1],imu[-1,0])
    knots=np.arange(lo,hi+1e-7,interval)
    if len(knots)<8:raise ValueError('Insufficient camera/IMU overlap')
    pc=np.column_stack([np.interp(knots,times,camera_positions[:,i]) for i in range(3)])
    lever=-rotation(knots).apply(np.asarray(t_body_camera))
    Iv=[];Ip=[];Av=[];Ap=[]
    for t0,t1 in zip(knots[:-1],knots[1:]):
        t=np.r_[t0,imu[(imu[:,0]>t0)&(imu[:,0]<t1),0],t1]
        acc=np.column_stack([np.interp(t,imu[:,0],imu[:,j]) for j in (1,2,3)])
        R=rotation(t).as_matrix();world=np.einsum('nij,nj->ni',R,acc)
        integrate=lambda x:np.trapezoid(x,t,axis=0)
        Iv.append(integrate(world));Ip.append(integrate((t1-t)[:,None]*world))
        Av.append(integrate(R));Ap.append(integrate((t1-t)[:,None,None]*R))
    dt=np.diff(knots);vpc=np.diff(pc,axis=0)/dt[:,None];vl=np.diff(lever,axis=0)/dt[:,None]
    A=[];b=[];mid=[]
    for i in range(1,len(dt)):
        dp=vpc[i]-vpc[i-1];dl=vl[i]-vl[i-1]
        integrated=Iv[i-1]+Ip[i]/dt[i]-Ip[i-1]/dt[i-1]
        bias=Av[i-1]+Ap[i]/dt[i]-Ap[i-1]/dt[i-1]
        A.append(np.column_stack([dp,-.5*(dt[i]+dt[i-1])*np.eye(3),bias]))
        b.append(integrated-dl);mid.append(knots[i])
    return np.asarray(A),np.asarray(b),np.asarray(mid)


def fit_scale(A,b,velocity_sigma=.05,bias_sigma=.2,gravity_sigma=.02):
    A=np.asarray(A).reshape(-1,7);b=np.asarray(b).ravel()
    scale_column=A[:,0];nuisance=A[:,1:]
    projected=scale_column-nuisance@np.linalg.lstsq(nuisance,scale_column,rcond=1e-8)[0]
    info=float(np.dot(projected,projected))
    fraction=float(np.linalg.norm(projected)/max(np.linalg.norm(scale_column),1e-12))
    g=-np.median(b.reshape(-1,3),axis=0)
    g=g/max(np.linalg.norm(g),1e-12)*GRAVITY
    x0=np.r_[1.,g,np.zeros(3)]
    def residual(x):
        data=(A@x-b)/velocity_sigma
        # Robustify measurements only. Physical bias/gravity priors remain
        # Gaussian: applying Huber to them lets a failed fit invent ~1g bias.
        robust=np.sign(data)*np.sqrt(np.where(abs(data)<=1,data*data,2*abs(data)-1))
        return np.r_[robust,x[4:]/bias_sigma,(np.linalg.norm(x[1:4])-GRAVITY)/gravity_sigma]
    low=np.r_[.1,np.full(6,-np.inf)];high=np.r_[10.,np.full(6,np.inf)]
    fit=least_squares(residual,x0,bounds=(low,high),loss='linear',max_nfev=300)
    x=fit.x;errors=(A@x-b).reshape(-1,3)
    return dict(scale=float(x[0]),gravity_world=x[1:4].tolist(),bias_body=x[4:].tolist(),
        gravity_norm=float(np.linalg.norm(x[1:4])),bias_norm=float(np.linalg.norm(x[4:])),
        residual_vector_median_mps=float(np.median(np.linalg.norm(errors,axis=1))),
        scale_excitation_fraction=fraction,data_only_scale_information=info,
        data_only_scale_sigma_proxy=float(velocity_sigma/np.sqrt(info)) if info>1e-16 else None,
        success=bool(fit.success),at_scale_bound=bool(x[0]<.1001 or x[0]>9.999),
        prior_loss='Gaussian bias and gravity norm; Huber measurements only',
        velocity_sigma=velocity_sigma,bias_sigma=bias_sigma,gravity_sigma=gravity_sigma,
        limitations='Fixed visual rotations; nominal residual/IMU bias priors are not calibrated covariance. Excitation and cross-split stability must be checked.')
