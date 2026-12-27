"""Raw visual/depth + native GTSAM AHRS factors, with a drifting gyro bias.

Pose3 states are shared by image reprojections and gyroscope factors. The small
adapter delegates rotation residuals, bias correction and Jacobians to GTSAM;
it only embeds Rot3 derivatives in Pose3 tangents. No accelerometer factors or
published-pose pseudo-measurements enter this graph.
"""
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from graph_vio import GraphVIO


class GyroStream:
    def __init__(self,times,rates,*,density,max_gap_s,time_offset_s=0.):
        import gtsam
        self.t=np.asarray(times,float)+float(time_offset_s)
        self.w=np.asarray(rates,float)
        if (self.t.ndim!=1 or len(self.t)<2 or self.w.shape!=(len(self.t),3)
                or not np.isfinite(self.t).all() or not np.isfinite(self.w).all()
                or not (np.diff(self.t)>0).all()):
            raise ValueError('Gyro requires finite increasing seconds and Nx3 rad/s')
        if not np.isfinite([density,max_gap_s,time_offset_s]).all() or min(density,max_gap_s)<=0:
            raise ValueError('Positive gyro density/max gap and finite time offset required')
        self.max_gap=float(max_gap_s);self.params=gtsam.PreintegratedRotationParams()
        self.params.setGyroscopeCovariance(np.eye(3)*density**2)

    def preintegrate(self,start,end,bias):
        import gtsam
        if not np.isfinite([start,end]).all() or end<=start or start<self.t[0]:
            raise ValueError('Invalid or uncovered gyro interval')
        bias=np.asarray(bias,float)
        if bias.shape!=(3,) or not np.isfinite(bias).all():raise ValueError('Finite body-frame gyro bias required')
        lo=np.searchsorted(self.t,start,side='right')-1
        hi=np.searchsorted(self.t,end,side='left')
        knots=np.r_[start,self.t[lo+1:hi],end]
        ids=np.searchsorted(self.t,knots[:-1],side='right')-1
        if np.any(knots[1:]-self.t[ids]>self.max_gap*(1+1e-9)):
            raise ValueError('Gyro dropout or unavailable past-only endpoint coverage')
        pam=gtsam.PreintegratedAhrsMeasurements(self.params,bias)
        for dt,w in zip(np.diff(knots),self.w[ids]):pam.integrateMeasurement(w,float(dt))
        return pam,float(self.t[ids[-1]])


def pose_gyro_factor(i,j,pam,*,rotation_floor_rad,fixed_bias=None,bias_index=None):
    """Use native AHRS on the rotations of the same Pose3s used by pixels."""
    import gtsam as g
    if not np.isfinite(rotation_floor_rad) or rotation_floor_rad<0:raise ValueError('Invalid rotation noise floor')
    native=g.AHRSFactor(0,1,2,pam)
    outer=[g.symbol('x',int(i)),g.symbol('x',int(j))]
    if fixed_bias is None:outer.append(g.symbol('b',int(i if bias_index is None else bias_index)))
    else:
        fixed_bias=np.asarray(fixed_bias,float).copy()
        if fixed_bias.shape!=(3,) or not np.isfinite(fixed_bias).all():raise ValueError('Invalid fixed gyro bias')
    covariance=pam.preintMeasCov()+np.eye(3)*rotation_floor_rad**2
    noise=g.noiseModel.Gaussian.Covariance(covariance)
    def error(f,values,H):
        local=g.Values();local.insert(0,values.atPose3(outer[0]).rotation());local.insert(1,values.atPose3(outer[1]).rotation())
        local.insert(2,values.atVector(outer[2]) if fixed_bias is None else fixed_bias)
        if H is not None:
            gaussian=native.linearize(local);A,_=gaussian.jacobian()
            unwhitened=np.linalg.solve(native.noiseModel().R(),A)
            columns={key:unwhitened[:,3*k:3*k+3] for k,key in enumerate(gaussian.keys())}
            H[0]=np.asfortranarray(np.c_[columns[0],np.zeros((3,3))])
            H[1]=np.asfortranarray(np.c_[columns[1],np.zeros((3,3))])
            if fixed_bias is None:H[2]=np.asfortranarray(columns[2])
        return native.unwhitenedError(local)
    return g.CustomFactor(noise,outer,error)


class GyroVisualGraph(GraphVIO):
    """Existing raw image graph with gyro-only states and native bias estimation.

    ``gyro_mode`` selects three paired controls: visual, fixed, estimate.
    Visual measurements have exactly the same ownership/deduplication in all.
    """
    def __init__(self,path,times,out):
        super().__init__(path,times,out)
        c=self.config;self.mode=c.get('gyro_mode','estimate')
        if self.mode not in ('visual','fixed','estimate'):raise ValueError('gyro_mode must be visual, fixed or estimate')
        self.bias0=np.asarray(c['gyro_bias_rad_s'],float)
        self.bias_sigma=float(c['gyro_bias_sigma']);self.bias_walk=float(c['noise']['gyro_bias_walk'])
        self.bias_available_after_s=float(c.get('bias_available_after_s',self.times[0]))
        if not np.isfinite(self.bias_available_after_s):raise ValueError('Finite calibration availability time required')
        if not np.isfinite([self.bias_sigma,self.bias_walk]).all() or min(self.bias_sigma,self.bias_walk)<=0:
            raise ValueError('Positive initial gyro bias uncertainty and random-walk density required')
        self.out.mkdir(parents=True,exist_ok=True)
        self.emitted_path=self.out/'gyro_visual_as_emitted.txt';self.emitted=None;self.last_emitted_time=None
        self.summary.update(gyro_mode=self.mode,gravity_estimated=False,accelerometer_used=False,
            velocity_estimated=False,bias_estimated=self.mode=='estimate',
            backend='GTSAM native AHRSFactor + raw anchored visual/depth, BatchFixedLagSmoother',
            optimizer='Native Levenberg-Marquardt, max10 iterations, multifrontal QR',
            bias_policy='per-keyframe random walk' if self.mode=='estimate' else self.mode,
            gyro_latest_sample_used_s=None,gyro_factor_library='GTSAM AHRSFactor',
            complete_objective_checked=False)

    def make_stream(self):
        c=self.config
        return GyroStream(self.imu[:,0]*1e-9,self.imu[:,1:4],density=c['gyro_density'],max_gap_s=c['max_gap_s'],time_offset_s=c['time_offset_s'])

    def make_smoother(self):
        params=self.g.LevenbergMarquardtParams();params.setMaxIterations(10)
        params.setLinearSolverType('MULTIFRONTAL_QR')
        return self.g.BatchFixedLagSmoother(self.lag,params)

    def refine_estimate(self):
        # BatchFixedLagSmoother already completes its nonlinear LM solve.
        return self.estimate

    def update(self,poses,patches,intrinsics,targets,weights,ii,jj,kk,slam):
        total=int(max(ii.max().item(),jj.max().item()))+1
        if self.times[total-1]<self.bias_available_after_s:
            return poses,patches
        return super().update(poses,patches,intrinsics,targets,weights,ii,jj,kk,slam)

    def add_states(self,n,Twb,new,factors,stamps,active,now):
        g=self.g
        for k in range(self.created,n):
            x=self.key('x',k);seed=self.seed_pose(k,Twb,new);new.insert(x,seed)
            stamps[x]=float(self.times[k]-self.origin);active.add(x)
            if k==0:factors.add(g.PriorFactorPose3(x,seed,g.noiseModel.Isotropic.Sigma(6,1e-5)))
            seed_bias=self.bias0
            if k>0 and self.mode=='estimate':
                previous=self.key('b',k-1)
                source=new if new.exists(previous) else self.estimate
                seed_bias=source.atVector(previous)
            if self.mode=='estimate':
                b=self.key('b',k);new.insert(b,seed_bias);stamps[b]=stamps[x];active.add(b)
                if k==0:factors.add(g.PriorFactorVector(b,self.bias0,g.noiseModel.Isotropic.Sigma(3,self.bias_sigma)))
                else:
                    dt=float(self.times[k]-self.times[k-1])
                    factors.add(g.BetweenFactorVector(self.key('b',k-1),b,np.zeros(3),g.noiseModel.Isotropic.Sigma(3,self.bias_walk*np.sqrt(dt))))
            if k>0 and self.mode!='visual':
                # Missing IMU coverage is an error, never a silently reconnected chain.
                pam,last=self.stream.preintegrate(self.times[k-1],self.times[k],seed_bias)
                factors.add(pose_gyro_factor(k-1,k,pam,rotation_floor_rad=self.config['rotation_floor_rad'],fixed_bias=None if self.mode=='estimate' else self.bias0))
                self.summary['imu_factors']+=1;self.summary['gyro_latest_sample_used_s']=last
                if last>self.times[k]+1e-9:raise AssertionError('Future gyro used')
        self.created=n

    def summarize_states(self,n):
        if self.mode=='estimate':
            bias=self.estimate.atVector(self.key('b',n-1))
            if not np.isfinite(bias).all():raise FloatingPointError('Nonfinite gyro bias')
            # Match the optimizer's QR factorization. The Python Marginals
            # constructor only exposes Cholesky, which can fail on distant
            # landmarks even when the undamped QR system is well posed.
            marginal=self.smoother.getFactors().linearize(self.estimate).marginal([self.key('b',n-1)],self.g.EliminateQR)
            information,_=marginal.hessian()
            covariance=np.linalg.solve(information,np.eye(3))
            if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min()<=0:
                raise FloatingPointError('Invalid gyro-bias covariance')
            self.summary.update(latest_bias=bias.tolist(),bias_sigma_rad_s=np.sqrt(covariance.diagonal()).tolist(),covariance_factorization='Native undamped QR Gaussian marginal')
        elif self.mode=='fixed':self.summary['latest_bias']=self.bias0.tolist()

    def checked_update(self,*args):
        old=self.g.Values(self.estimate)
        initial=args[1] if len(args)>1 else self.g.Values()
        self.smoother.update(*(args or (self.g.NonlinearFactorGraph(),self.g.Values(),{})))
        theta=self.smoother.getLinearizationPoint()
        first=self.g.Values(theta)
        for key in theta.keys():
            source=old if old.exists(key) else initial
            if not source.exists(key):continue
            value=self.state_value(source,key)
            if self.g.Symbol(key).chr()==ord('l'):
                first.erase(key);first.insertPoint3(key,value)
            else:first.update(key,value)
        estimate=self.smoother.calculateEstimate()
        graph=self.smoother.getFactors()
        def cost(values):
            active=[];priors=[]
            for i in range(graph.size()):
                factor=graph.at(i)
                if factor is None:continue
                # BatchFixedLagSmoother stores each marginal factor's own anchor.
                (priors if type(factor).__name__=='LinearContainerFactor' else active).append(float(factor.error(values)))
            a=math.fsum(active);p=math.fsum(priors)
            return dict(active=a,marginal_prior=p,total=a+p,marginal_factors=len(priors))
        before=cost(first);after=cost(estimate);delta=math.fsum([after['active']-before['active'],after['marginal_prior']-before['marginal_prior']]);band=1e-5*max(1.,abs(before['active']))
        comparison=dict(before=before,after=after,complete_delta=delta,tolerance=band,
            accepted=bool(np.isfinite([before['total'],after['total'],delta]).all() and delta<=band))
        if not comparison['accepted']:
            raise FloatingPointError(f'Complete gyro/visual objective increased: {comparison}')
        limits=self.check_estimate(estimate)
        self.summary.update(checked_steps=self.summary['checked_steps']+1,
            step_cost_before=comparison['before']['total'],step_cost_after=comparison['after']['total'],
            log_rho_range=limits,complete_objective=comparison,complete_objective_checked=True)
        return estimate

    def predicted_cameras(self,Tcw):
        # Only accepted shared graph poses, no independent heading trajectory.
        cameras=np.asarray(Tcw,float).copy();valid=np.zeros(len(cameras),bool)
        if self.failed:return cameras,valid
        for k in range(len(cameras)):
            x=self.key('x',k)
            if self.estimate.exists(x):
                cameras[k]=np.linalg.inv(self.estimate.atPose3(x).matrix()@self.Tbc);valid[k]=True
        return cameras,valid

    def emit_current(self,t,*,output_frame):
        """Publish only this camera's accepted shared state, without rewriting history."""
        if self.failed:raise RuntimeError('Cannot emit a rejected graph state')
        if output_frame not in ('imu','camera'):raise ValueError('Unknown output frame')
        k=int(np.searchsorted(self.times,t))
        if k>=len(self.times) or abs(self.times[k]-t)>1e-8:raise ValueError('Unknown camera timestamp')
        key=self.key('x',k)
        if not self.estimate.exists(key):return False
        if self.last_emitted_time is not None and t<=self.last_emitted_time:
            raise ValueError('Published camera times must strictly increase')
        T=self.estimate.atPose3(key).matrix()
        if output_frame=='camera':T=T@self.Tbc
        if self.emitted is None:self.emitted=self.emitted_path.open('x',buffering=1)
        row=np.r_[t,T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()]
        self.emitted.write(' '.join(f'{v:.10f}' for v in row)+'\n');self.last_emitted_time=float(t)
        self.summary.update(emitted_frames=self.summary.get('emitted_frames',0)+1,
            as_emitted=True,history_rewritten=False,output_frame=output_frame,
            hard_heading_replacement=False)
        return True

    def save(self):
        if self.emitted is not None:self.emitted.flush()
        super().save()
