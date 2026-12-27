"""Opt-in CPU joint normal-equation backend for LEAP stereo BA.

Visual inverse depths are eliminated by the existing BA. This module adds IMU
factors to that same pose Schur system, solves poses/velocity/bias/gravity, then
returns the pose step so the caller also updates visual inverse depths.

Past poses are conditioned/fixed, as in LEAP's existing window. Only expired
IMU auxiliary states are marginalized. This is NOT full visual fixed-lag
marginalization: uncertainty of the conditioned past visual poses is omitted.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation
from imu_factor_reference import BodyState, array, rotation, body_pose_from_camera, camera_left_to_body_right_jacobian
from imu_preintegration import IMUNoise, IMUStream, factor_linearization


def positive(value,name):
    value=float(value)
    if not np.isfinite(value) or value<=0:raise ValueError(f'{name} must be finite and positive')
    return value


def vector(value,name):
    value=np.asarray(value,dtype=float)
    if value.shape!=(3,) or not np.isfinite(value).all():raise ValueError(f'{name} requires three finite SI values')
    return value


@dataclass
class GaussianPrior:
    H:np.ndarray
    rhs:np.ndarray
    origin:np.ndarray

    def at(self,x):
        return self.H,self.rhs-self.H@(x-self.origin)


def marginalize(H,rhs,keep,origin):
    """Eliminate disjoint expired variables; retain cross-information with g."""
    keep=np.asarray(keep,dtype=int);drop=np.setdiff1d(np.arange(len(rhs)),keep)
    A=H[np.ix_(drop,drop)];B=H[np.ix_(drop,keep)]
    solve=cho_solve(cho_factor(A,lower=True),np.column_stack((B,rhs[drop])))
    reduced=H[np.ix_(keep,keep)]-B.T@solve[:,:len(keep)]
    return GaussianPrior(.5*(reduced+reduced.T),rhs[keep]-B.T@solve[:,-1],origin[keep].copy())


def constrained_gravity_step(H,rhs,gravity,magnitude):
    """Equality-constrained GN in the tangent plane of the gravity sphere.

    Schur solution of the KKT system; no penalty-weight tuning. Gravity stays
    represented in world Cartesian coordinates, so the existing boundary
    prior remains a function of the same variables, restricted to the sphere.
    """
    factor=cho_factor(.5*(H+H.T),lower=True);a=np.zeros(len(rhs));norm=np.linalg.norm(gravity)
    if norm<1e-9:raise ValueError('Gravity collapsed')
    a[-3:]=gravity/norm
    both=cho_solve(factor,np.column_stack((rhs,a)));x=both[:,0];normal=both[:,1]
    return x-normal*((a@x-(magnitude-norm))/(a@normal))


class JointIMU:
    def __init__(self,stream,T_cb,config,out=None):
        self.stream=stream;self.T_cb=array(T_cb,(4,4)).copy()
        rotation(self.T_cb[:3,:3])
        if not np.allclose(self.T_cb[3],[0,0,0,1],atol=1e-12):raise ValueError('Invalid homogeneous camera/IMU transform')
        self.bridge=camera_left_to_body_right_jacobian(self.T_cb)
        self.config=config;self.gravity=vector(config['gravity_world'],'gravity_world').copy()
        self.boundary_policy=config.get('boundary_policy','conditional_history')
        if self.boundary_policy not in ('conditional_history','window_local'):
            raise ValueError('Unknown IMU boundary policy')
        self.auxiliary_policy=config.get('auxiliary_policy','profile' if self.boundary_policy=='window_local' else 'legacy_damped')
        if self.auxiliary_policy not in ('legacy_damped','profile'):
            raise ValueError('Unknown auxiliary solve policy')
        # A window-local experiment discards expired conditional information.
        # A broad velocity prior is numerical regularization, not a measured
        # speed. Do not recenter it at an estimate derived from visual data.
        self.window_velocity_sigma=positive(config.get('window_velocity_sigma',1e6),'window_velocity_sigma')
        self.gravity_norm=positive(config['gravity_magnitude'],'gravity_magnitude')
        self.gravity_norm_sigma=positive(config['gravity_norm_sigma'],'gravity_norm_sigma')
        self.gravity_constraint=config.get('gravity_constraint','gaussian')
        self.preintegration_backend=config.get('preintegration_backend','scalar')
        if self.gravity_constraint not in ('gaussian','sphere'):raise ValueError('Unknown gravity constraint')
        if self.auxiliary_policy=='profile' and self.gravity_constraint!='gaussian':
            raise ValueError('Auxiliary profile currently requires Gaussian gravity norm')
        if self.preintegration_backend not in ('scalar','batched'):raise ValueError('Unknown preintegration backend')
        if not np.isclose(np.linalg.norm(self.gravity),self.gravity_norm,rtol=.02):
            raise ValueError('Initial gravity must have the configured physical magnitude')
        if self.gravity_constraint=='sphere':self.gravity*=self.gravity_norm/np.linalg.norm(self.gravity)
        self.initial_velocity=vector(config['initial_velocity_world'],'initial_velocity_world')
        ba=vector(config['initial_accel_bias'],'initial_accel_bias');bg=vector(config['initial_gyro_bias'],'initial_gyro_bias')
        self.initial_bias=np.r_[ba,bg]
        self.initial_sigma=np.r_[np.repeat(positive(config['initial_velocity_sigma'],'initial_velocity_sigma'),3),
            np.repeat(positive(config['initial_accel_bias_sigma'],'initial_accel_bias_sigma'),3),
            np.repeat(positive(config['initial_gyro_bias_sigma'],'initial_gyro_bias_sigma'),3),
            np.repeat(positive(config['initial_gravity_sigma'],'initial_gravity_sigma'),3)]
        self.aux=[];self.boundary=0;self.prior=None;self.steps=0;self.marginalized_edges=0
        self.out=Path(out) if out is not None else None
        if self.out is not None:self.out.mkdir(parents=True,exist_ok=True)

    @classmethod
    def from_config(cls,imu,T_cb,config,out=None):
        if not config.get('calibration_source') or not config.get('initialization_source'):
            raise ValueError('Record calibration_source and initialization_source explicitly')
        noise=IMUNoise(**config['noise'])
        imu=np.asarray(imu,dtype=float)
        if imu.ndim!=2 or imu.shape[1]!=7:raise ValueError('Expected ASL IMU columns [time_ns,wx,wy,wz,ax,ay,az]')
        stream=IMUStream(imu[:,0]/1e9,imu[:,1:4],imu[:,4:7],noise,
            max_gap_s=config['max_gap_s'],time_offset_s=config['imu_to_camera_offset_s'])
        return cls(stream,T_cb,config,out)

    def states(self,T_cw,start=0):
        # Older poses are conditioned and no expired factor reads them again.
        # Keep global indices, but avoid O(total trajectory length) conversions
        # and SO3 validation at every sliding-window BA iteration.
        result=[None]*start
        for T,a in zip(T_cw[start:],self.aux[start:]):
            body=body_pose_from_camera(T,self.T_cb)
            result.append(BodyState(body[:3,:3],body[:3,3],a[:3],a[3:]))
        return result

    def ensure_states(self,T_cw,times):
        if len(T_cw)!=len(times) or len(times)<2 or not np.all(np.diff(times)>0):
            raise ValueError('Joint BA needs ordered camera poses and timestamps')
        if len(self.aux)>len(times):raise ValueError('Pose removal/reindexing is unsupported by conditional IMU backend')
        while len(self.aux)<len(times):
            k=len(self.aux)
            if not k:self.aux.append(np.r_[self.initial_velocity,self.initial_bias].copy())
            else:
                prev=self.aux[-1];body=body_pose_from_camera(T_cw[k-1],self.T_cb)
                m=self.stream.integrate(times[k-1],times[k],prev[3:])
                self.aux.append(np.r_[prev[:3]+self.gravity*m.dt+body[:3,:3]@m.delta_v,prev[3:]])
        if self.prior is None:
            origin=np.r_[self.aux[0],self.gravity]
            self.prior=GaussianPrior(np.diag(1/self.initial_sigma**2),np.zeros(12),origin)

    def advance(self,states,times,boundary):
        if boundary<self.boundary:raise ValueError('Optimization boundary cannot move backwards')
        while self.boundary<boundary:
            i=self.boundary;m=self.stream.integrate(times[i],times[i+1],states[i].bias)
            r,Ji,Jj,Jg=factor_linearization(states[i],states[i+1],self.gravity,m)
            # Condition both old poses; keep their auxiliary velocities/biases and g.
            J=np.column_stack((Ji[:,6:],Jj[:,6:],Jg))
            H=J.T@J;rhs=-J.T@r;x=np.r_[self.aux[i],self.aux[i+1],self.gravity]
            ids=np.r_[np.arange(9),np.arange(18,21)]
            Hp,yp=self.prior.at(x[ids]);H[np.ix_(ids,ids)]+=Hp;rhs[ids]+=yp
            keep=np.arange(9,21)
            self.prior=marginalize(H,rhs,keep,x)
            self.boundary+=1;self.marginalized_edges+=1

    def normal_equations(self,T_cw,times,fixedp):
        if not hasattr(self,'first_optimized_aux_index'):self.first_optimized_aux_index=fixedp-1
        times=np.asarray(times,dtype=float);self.ensure_states(T_cw,times)
        if not 1<=fixedp<len(times):raise ValueError('At least first pose fixed and one pose free required')
        b=fixedp-1
        if self.boundary_policy=='window_local':
            if b<self.boundary:raise ValueError('Optimization boundary cannot move backwards')
            self.boundary=b
            sigma=self.initial_sigma.copy();sigma[:3]=self.window_velocity_sigma
            # The same declared physical initialization prior, exactly once
            # within the active objective. No expired factor, previous prior,
            # optimized boundary velocity or GT creates a new measurement.
            origin=np.r_[self.initial_velocity,self.initial_bias,vector(self.config['gravity_world'],'gravity_world')]
            self.prior=GaussianPrior(np.diag(1/sigma**2),np.zeros(12),origin)
            states=self.states(T_cw,start=b)
        else:
            states=self.states(T_cw,start=min(self.boundary,b));self.advance(states,times,b)
        n=len(times);np_=6*(n-fixedp);na=n-b;D=np_+9*na+3
        H=np.zeros((D,D));rhs=np.zeros(D);cost=0.;block_chi2=np.zeros(5)
        measurements=(self.stream.integrate_many(times[b:n-1],times[b+1:n],np.array([states[i].bias for i in range(b,n-1)]))
            if self.preintegration_backend=='batched' else [self.stream.integrate(times[i],times[i+1],states[i].bias) for i in range(b,n-1)])
        for i,m in zip(range(b,n-1),measurements):
            r,Ji,Jj,Jg=factor_linearization(states[i],states[i+1],self.gravity,m)
            J=np.zeros((15,D))
            for k,Jk in ((i,Ji),(i+1,Jj)):
                if k>=fixedp:J[:,6*(k-fixedp):6*(k-fixedp+1)]=Jk[:,:6]@self.bridge
                start=np_+9*(k-b);J[:,start:start+9]=Jk[:,6:]
            J[:,-3:]=Jg
            H+=J.T@J;rhs-=J.T@r;cost+=float(r@r)
            block_chi2+=np.sum(r.reshape(5,3)**2,axis=1)
        ids=np.r_[np.arange(np_,np_+9),np.arange(D-3,D)]
        Hp,yp=self.prior.at(np.r_[self.aux[b],self.gravity])
        H[np.ix_(ids,ids)]+=Hp;rhs[ids]+=yp
        norm=np.linalg.norm(self.gravity)
        if norm<1e-6:raise ValueError('Gravity collapsed')
        rg=(norm-self.gravity_norm)/self.gravity_norm_sigma
        Jg=self.gravity/(norm*self.gravity_norm_sigma)
        H[-3:,-3:]+=np.outer(Jg,Jg);rhs[-3:]-=Jg*rg
        cost+=rg**2
        return H,rhs,dict(pose_dim=np_,aux_count=na,boundary=b,imu_chi2=cost,active_edges=n-1-b,
            boundary_policy=self.boundary_policy,time_s=float(times[-1]-times[0]),
            block_chi2=dict(zip(('rotation','position','velocity','ba','bg'),block_chi2.tolist())))

    def solve(self,T_cw,times,fixedp,S,y,ep=10.,lm=1e-4):
        H,rhs,info=self.normal_equations(T_cw,times,fixedp);np_=info['pose_dim']
        S=np.asarray(S,dtype=float);y=np.asarray(y,dtype=float).reshape(-1)
        if S.shape!=(np_,np_) or y.shape!=(np_,) or not np.isfinite(S).all() or not np.isfinite(y).all():
            raise ValueError('Visual Schur system shape/values invalid')
        H[:np_,:np_]+=S;rhs[:np_]+=y
        if self.auxiliary_policy=='profile':
            # Eliminate unconstrained auxiliary increments BEFORE pose LM.
            # LM on velocity increments invents a preference for the seed
            # speed, even on an exactly unobservable constant-speed motion.
            aux=cho_factor(.5*(H[np_:,np_:]+H[np_:,np_:].T),lower=True)
            profiled=cho_solve(aux,np.column_stack((H[np_:,:np_],rhs[np_:])))
            reduced=H[:np_,:np_]-H[:np_,np_:]@profiled[:,:np_]
            reduced=.5*(reduced+reduced.T)
            reduced_rhs=rhs[:np_]-H[:np_,np_:]@profiled[:,-1]
            reduced[np.diag_indices_from(reduced)]+=ep+lm*np.maximum(np.diag(reduced),0.)+1e-9
            dp=cho_solve(cho_factor(reduced,lower=True),reduced_rhs)
            step=np.r_[dp,profiled[:,-1]-profiled[:,:np_]@dp]
            visual_step=cho_solve(cho_factor(.5*(S+S.T)+np.diag(ep+lm*np.maximum(np.diag(S),0.)+1e-9),lower=True),y)
            info.update(auxiliary_LM=False,visual_only_pose_step_norm=float(np.linalg.norm(visual_step)),
                delta_from_visual_norm=float(np.linalg.norm(dp-visual_step)),
                visual_quadratic_change=float(dp@S@dp-2*y@dp),
                boundary_velocity_prior_sigma=(self.window_velocity_sigma if self.boundary_policy=='window_local' else float(self.initial_sigma[0])))
        else:
            damping=lm*np.maximum(np.diag(H),0.)+1e-9;damping[:np_]+=ep
            H[np.diag_indices_from(H)]+=damping
            step=(constrained_gravity_step(H,rhs,self.gravity,self.gravity_norm) if self.gravity_constraint=='sphere'
                  else cho_solve(cho_factor(.5*(H+H.T),lower=True),rhs))
        if not np.isfinite(step).all():raise FloatingPointError('Nonfinite joint BA step')
        start=np_;b=info['boundary']
        for k in range(info['aux_count']):self.aux[b+k]=self.aux[b+k]+step[start+9*k:start+9*(k+1)]
        self.gravity=self.gravity+step[-3:];self.steps+=1
        if self.gravity_constraint=='sphere':self.gravity*=self.gravity_norm/np.linalg.norm(self.gravity)
        if self.out is not None:
            with (self.out/'imu_iterations.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=self.steps,**info,gravity_world=self.gravity.tolist(),
                    max_camera_quaternion_norm_error=getattr(self,'max_camera_quaternion_norm_error',0.),
                    gravity_norm=float(np.linalg.norm(self.gravity)),pose_step_norm=float(np.linalg.norm(step[:np_])),
                    latest_velocity_world=self.aux[-1][:3].tolist(),latest_bias=self.aux[-1][3:].tolist(),
                    marginalized_edges=self.marginalized_edges))+'\n')
        return step[:np_].reshape(-1,6)

    def save(self,times):
        if self.out is None:return
        (self.out/'imu_config.json').write_text(json.dumps(self.config,indent=2)+'\n')
        if not self.aux:return
        np.savez_compressed(self.out/'imu_state.npz',timestamps=np.asarray(times[:len(self.aux)]),
            velocity_world=np.asarray(self.aux)[:,:3],bias_ba_bg=np.asarray(self.aux)[:,3:],gravity_world=self.gravity,
            boundary=self.boundary,marginalized_edges=self.marginalized_edges,
            first_optimized_aux_index=getattr(self,'first_optimized_aux_index',0))


def camera_matrices_from_pose_data(data):
    """Construct true SO3 in float64 from LEAP's fp32 [t,xyzw] storage.

    A fp32 rotation matrix is not exactly orthogonal; inverse(T_cw) amplifies
    its roundoff. Normalize the underlying quaternion instead of relaxing the
    mathematical SO3 contract. Reject drift beyond a small numerical budget.
    """
    data=np.asarray(data,dtype=float)
    if data.ndim!=2 or data.shape[1]!=7 or not np.isfinite(data).all():raise ValueError('Invalid camera pose storage')
    norms=np.linalg.norm(data[:,3:],axis=1);error=float(np.max(np.abs(norms-1.)))
    if error>2e-5:raise ValueError(f'Camera quaternion norm drift exceeds fp32 numerical budget: {error}')
    T=np.tile(np.eye(4),(len(data),1,1));T[:,:3,3]=data[:,:3]
    T[:,:3,:3]=Rotation.from_quat(data[:,3:]/norms[:,None]).as_matrix()
    return T,error


def torch_joint_step(backend,poses,times,fixedp,S,y,ep):
    """Thin adapter; CPU float64 solve, pose step returned to original device/dtype."""
    import torch
    n=S.shape[1];total=n+fixedp
    matrices,norm_error=camera_matrices_from_pose_data(poses.data[0,:total].detach().cpu().double().numpy())
    backend.max_camera_quaternion_norm_error=max(getattr(backend,'max_camera_quaternion_norm_error',0.),norm_error)
    dense=S[0].permute(0,2,1,3).reshape(6*n,6*n).detach().cpu().double().numpy()
    rhs=y.reshape(-1).detach().cpu().double().numpy()
    step=backend.solve(matrices,np.asarray(times[:total]),fixedp,dense,rhs,ep=ep)
    return torch.as_tensor(step,dtype=S.dtype,device=S.device).reshape(1,n,1,6,1)
