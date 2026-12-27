"""Gyro/bias augmentation of the existing LEAP raw visual/depth Schur system.

Bias is constant in the short current BA window. Past camera poses are
conditioned, exactly as in the visual backend. This is not a full marginal
posterior: only the startup prior, propagated by the declared bias walk, is
used again. Previous estimates are seeds, not repeated information priors.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from gyro_bias_graph import GyroStream,pose_gyro_factor
from imu_rotation import load_sidecar
from imu_factor_reference import camera_left_to_body_right_jacobian


class GyroBiasBA:
    def __init__(self,path,times,out):
        import gtsam as g
        self.g=g;self.config,imu,_=load_sidecar(path);c=self.config
        self.mode=c.get('gyro_mode','estimate')
        if self.mode not in ('visual','fixed','estimate'):raise ValueError('Unknown gyro mode')
        self.Tcb=np.linalg.inv(np.asarray(c['T_imu_cam'],float));self.bridge=camera_left_to_body_right_jacobian(self.Tcb)
        self.bias0=np.asarray(c['gyro_bias_rad_s'],float);self.bias=self.bias0.copy();self.sigma0=float(c['gyro_bias_sigma']);self.walk=float(c['noise']['gyro_bias_walk'])
        if not np.isfinite(self.walk) or self.walk<=0:raise ValueError('Positive bias walk required')
        self.available=float(c['bias_available_after_s'] if 'bias_available_after_s' in c else float(times[0])+4.);self.stream=GyroStream(imu[:,0]*1e-9,imu[:,1:4],density=c['gyro_density'],max_gap_s=c['max_gap_s'],time_offset_s=c['time_offset_s']);self.cache={};self.steps=0
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.summary=dict(backend='LEAP visual/depth Schur + nativeGTSAM AHRS sharedpose/bias',gyro_mode=self.mode,bias_estimated=self.mode=='estimate',accelerometer_used=False,gravity_estimated=False,velocity_estimated=False,pose_measurements_used=False,full_marginalization=False,bias_window_model='One constant bodygyro-bias per short current BA window',bias_prior='Only startup mean, process-variance propagated to windowstart; posterior never recycled',past_pose_uncertainty='Conditioned as originalLEAP, not fullposterior',max_gyro_time_used_s=None,steps=0)

    def active(self,t):return self.mode!='visual' and t>=self.available

    def solve(self,Tcw,times,fixedp,S,y,*,ep=100.,lm=1e-4):
        g=self.g;started=time.perf_counter();Tcw=np.asarray(Tcw,float);times=np.asarray(times,float);S=np.asarray(S,float);y=np.asarray(y,float);n=len(Tcw)-fixedp;nx=6*n;estimate=self.mode=='estimate';d=nx+3*estimate
        if not self.active(times[-1]):raise ValueError('Gyro solver called before calibration availability or in visual mode')
        if S.shape!=(nx,nx) or y.shape!=(nx,) or not np.isfinite(S).all() or not np.isfinite(y).all():raise ValueError('Finite visual Schur matrix/rhs required')
        S=.5*(S+S.T);H=np.zeros((d,d));H[:nx,:nx]=S;rhs=np.r_[y,np.zeros(d-nx)];values=g.Values();start=max(0,fixedp-1)
        for i in range(start,len(Tcw)):values.insert(g.symbol('x',i),g.Pose3(np.linalg.inv(Tcw[i])@self.Tcb))
        if estimate:values.insert(g.symbol('b',0),self.bias)
        factors=[];latest=-np.inf
        for i in range(start,len(Tcw)-1):
            key=(float(times[i]),float(times[i+1]))
            if key not in self.cache:self.cache[key]=self.stream.preintegrate(*key,self.bias0)
            pam,last=self.cache[key];latest=max(latest,last)
            f=pose_gyro_factor(i,i+1,pam,rotation_floor_rad=self.config['rotation_floor_rad'],fixed_bias=None if estimate else self.bias0,bias_index=0);factors.append(f)
            linear=f.linearize(values);A,b=linear.jacobian();J=np.zeros((3,d));column=0
            for key in linear.keys():
                symbol=g.Symbol(key);is_bias=symbol.chr()==ord('b');width=3 if is_bias else 6;block=A[:,column:column+width];column+=width
                if is_bias:J[:,nx:]=block
                elif symbol.index()>=fixedp:
                    offset=6*(symbol.index()-fixedp);J[:,offset:offset+6]=block@self.bridge
            H+=J.T@J;rhs+=J.T@b
        if latest>times[-1]+1e-9:raise AssertionError('Future gyro used')
        variance=self.sigma0**2+self.walk**2*max(float(times[start])-self.available,0.)
        self.prior_variance=variance
        if estimate:H[nx:,nx:]+=np.eye(3)/variance;rhs[nx:]-=(self.bias-self.bias0)/variance
        damping=np.diag(ep+lm*np.maximum(np.diag(S),0.))
        if estimate:
            bb=cho_factor(H[nx:,nx:],lower=True);cross=cho_solve(bb,H[nx:,:nx]);rb=cho_solve(bb,rhs[nx:]);reduced=H[:nx,:nx]-H[:nx,nx:]@cross;reduced_rhs=rhs[:nx]-H[:nx,nx:]@rb
            dx=cho_solve(cho_factor(.5*(reduced+reduced.T)+damping,lower=True),reduced_rhs);db=cho_solve(bb,rhs[nx:]-H[nx:,:nx]@dx)
        else:dx=cho_solve(cho_factor(H+damping,lower=True),rhs);db=np.zeros(3)
        if not np.isfinite(np.r_[dx,db]).all():raise FloatingPointError('Nonfinite joint gyro/visual step')
        nonlinear_visual=getattr(self,'visual_energy',None)
        from functools import lru_cache
        @lru_cache(maxsize=12)
        def visual_cost(alpha):
            if nonlinear_visual is not None: return nonlinear_visual(alpha,dx)
            delta=alpha*dx
            return float(.5*delta@S@delta-y@delta)
        def energy(alpha):
            v=g.Values(values);delta=alpha*dx
            for i in range(fixedp,len(Tcw)):
                e=delta[(i-fixedp)*6:(i-fixedp+1)*6];camera=g.Pose3.Expmap(np.r_[e[3:],e[:3]]).matrix()@Tcw[i]
                v.update(g.symbol('x',i),g.Pose3(np.linalg.inv(camera)@self.Tcb))
            bias=self.bias+alpha*db if estimate else self.bias0
            if estimate:v.update(g.symbol('b',0),bias)
            return float(visual_cost(alpha)+sum(f.error(v) for f in factors)+(.5*np.sum((bias-self.bias0)**2)/variance if estimate else 0.))
        before=energy(0.);alpha=0.;after=before
        if not np.isfinite(before): raise FloatingPointError('Nonfinite current joint nonlinear cost')
        for a in 2.**-np.arange(9):
            cost=energy(float(a))
            if np.isfinite(cost) and cost<=before+1e-10*max(1.,abs(before)):alpha=float(a);after=cost;break
        self.accepted_alpha=alpha
        self.visual_cost_before=visual_cost(0.)
        self.visual_cost_after=visual_cost(alpha)
        if estimate:self.bias=self.bias+alpha*db
        sigma=None;covariance_status='Not estimated in fixed mode'
        if estimate:
            try:
                covariance=cho_solve(cho_factor(.5*(H+H.T),lower=True),np.eye(d))[-3:,-3:]
                if np.isfinite(covariance).all() and np.linalg.eigvalsh(covariance).min()>0:sigma=np.sqrt(covariance.diagonal()).tolist();covariance_status='Undamped conditional local curvature; fixed past/depth linearization, not calibrated posterior'
                else:covariance_status='Unavailable: nonpositive conditional covariance'
            except np.linalg.LinAlgError:covariance_status='Unavailable: singular undamped conditional system'
        self.steps+=1;self.summary.update(steps=self.steps,time_s=float(times[-1]),window_start_s=float(times[start]),latest_bias=self.bias.tolist(),bias_sigma_rad_s=sigma,covariance_status=covariance_status,prior_variance=variance,prior_mean=self.bias0.tolist(),max_gyro_time_used_s=latest,step_scale=alpha,energy_before=before,energy_after=after,energy_scope=('Full nonlinear visual/depth Student-t on frozen support + exact nativegyro + startup bias prior' if nonlinear_visual is not None else 'Profiled visual quadratic + exact nativegyro + startup bias prior; not full nonlinear pixel objective'),CPU_step_s=time.perf_counter()-started)
        with (self.out/'gyro_bias_ba_iterations.jsonl').open('a') as f:f.write(json.dumps(self.summary)+'\n')
        return (alpha*dx).reshape(n,6)

    def save(self):
        (self.out/'gyro_bias_ba_summary.json').write_text(json.dumps(dict(summary=self.summary,config=self.config),indent=2))
