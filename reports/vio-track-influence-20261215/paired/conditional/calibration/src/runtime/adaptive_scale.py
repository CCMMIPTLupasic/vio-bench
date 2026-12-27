"""15-second scale observations and an uncertainty-aware log-scale monitor.

No GT inputs, no torch. Confidence is a diagnostic score, NOT a calibrated
probability. Observations must come from an *uncorrected reference trajectory*;
feeding corrected positions back would repeatedly apply the same correction.
The current replay uses saved offline poses: chronological consumption is not
an online VO validation. Disjoint windows still share visual model errors.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from inertial_scale import constraints, fit_scale


@dataclass(frozen=True)
class ScaleConfig:
    window_s: float = 15.
    period_s: float = 15.
    integration_s: float = 1.
    measurement_log_sigma_floor: float = .05
    process_log_sigma_per_sqrt_s: float = .02/math.sqrt(15)
    disagreement_memory_s: float = 60.
    confidence_reference_log_sigma: float = .05
    stereo_reference_log_sigma: float = .10
    minimum_excitation_fraction: float = .1
    maximum_measurement_log_sigma: float = .5
    minimum_scale: float = .5
    maximum_scale: float = 2.
    velocity_sigma: float = .05
    bias_sigma: float = .2
    gravity_sigma: float = .02

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('All adaptive-scale configuration values must be positive finite')
        if self.period_s < self.window_s:
            raise ValueError('Overlapping windows cannot count as independent updates')
        if self.minimum_scale >= self.maximum_scale or self.minimum_excitation_fraction > 1:
            raise ValueError('Invalid scale range/excitation threshold')


class ScaleMonitor:
    """Scalar random walk with a separate model-disagreement variance.

    P is conditional filtering variance; D records excess innovation variance.
    D decays only on new observations, never just because time passed.
    Baseline stereo log-scale0 provides independent regularization (not a
    measured covariance of physical baseline). No parameter is tuned with GT.
    """
    def __init__(self, config=None):
        self.config = config or ScaleConfig()
        self.mean = 0.
        self.variance = None
        self.disagreement = 0.
        self.time = None
        self.last_accepted = None
        self.last_support_end = None
        self.accepted = 0
        self.consistent_streak = 0

    def snapshot(self, now):
        now = float(now)
        if not math.isfinite(now) or (self.time is not None and now < self.time-1e-8):
            raise ValueError('Monitor time cannot run backwards')
        c = self.config
        if self.variance is None:
            return dict(available_s=now, observed=False, scale=1., log_sigma=None,
                        confidence=0., age_s=None, consistent_streak=0,
                        fused_log_mean=0., fused_log_sigma=0., apply=False)
        dt = now-self.time
        conditional = self.variance+c.process_log_sigma_per_sqrt_s**2*dt
        total = conditional+self.disagreement
        reference = c.stereo_reference_log_sigma**2
        fused_var = total*reference/(total+reference)
        return dict(available_s=now, observed=True, scale=math.exp(self.mean),
                    log_sigma=math.sqrt(total), conditional_log_sigma=math.sqrt(conditional),
                    disagreement_log_sigma=math.sqrt(self.disagreement),
                    confidence=c.confidence_reference_log_sigma**2/(c.confidence_reference_log_sigma**2+total),
                    age_s=now-self.last_accepted, consistent_streak=self.consistent_streak,
                    fused_log_mean=self.mean*reference/(total+reference),
                    fused_log_sigma=math.sqrt(fused_var), apply=True)

    def update(self, available_s, support_start_s, support_end_s, fit):
        now=float(available_s);start=float(support_start_s);end=float(support_end_s)
        if not all(math.isfinite(v) for v in (now,start,end)) or start>=end or now<end-1e-8:
            raise ValueError('Observation must have completed support by availability time')
        if self.last_support_end is not None and start<self.last_support_end-1e-7:
            raise ValueError('Repeated/overlapping windows must not create confidence')
        before=self.snapshot(now);c=self.config
        if self.variance is not None:
            self.variance += c.process_log_sigma_per_sqrt_s**2*(now-self.time)
        self.time=now;self.last_support_end=end
        reason=None;measurement_var=None
        if fit is None:reason='insufficient_support'
        elif not fit.get('success') or fit.get('at_scale_bound'):reason='optimizer_failed_or_bound'
        else:
            s=fit.get('scale');sigma=fit.get('data_only_scale_sigma_proxy');excitation=fit.get('scale_excitation_fraction',0)
            residual=fit.get('residual_vector_median_mps')
            if s is None or not math.isfinite(s) or not c.minimum_scale<=s<=c.maximum_scale:reason='scale_outside_model_range'
            elif sigma is None or not math.isfinite(sigma) or sigma<=0 or excitation<c.minimum_excitation_fraction:reason='scale_unobservable'
            elif residual is None or not math.isfinite(residual) or residual<0:reason='invalid_residual'
            else:
                measurement_var=max((sigma/s)**2,c.measurement_log_sigma_floor**2)*max(1.,(residual/c.velocity_sigma)**2)
                if math.sqrt(measurement_var)>c.maximum_measurement_log_sigma:reason='measurement_too_uncertain'
        innovation=None;normalized=None
        if reason is not None:
            self.consistent_streak=0
            if self.variance is not None:self.disagreement+=c.process_log_sigma_per_sqrt_s**2*c.period_s
        else:
            z=math.log(fit['scale'])
            if self.variance is None:
                self.mean=z;self.variance=measurement_var;self.consistent_streak=1
            else:
                innovation=z-self.mean
                expected=self.variance+measurement_var+self.disagreement
                normalized=innovation/math.sqrt(expected)
                decay=math.exp(-(end-start)/c.disagreement_memory_s)
                excess=max(0.,innovation**2-(self.variance+measurement_var))
                self.disagreement=decay*self.disagreement+(1-decay)*excess
                # Unexpected changes inflate uncertainty in the observation and
                # the applied correction. Never treat a large jump as precise.
                effective=measurement_var+self.disagreement
                gain=self.variance/(self.variance+effective)
                self.mean+=gain*innovation;self.variance*=1-gain
                self.consistent_streak=self.consistent_streak+1 if abs(normalized)<=2 else 0
            self.last_accepted=now;self.accepted+=1
        result=self.snapshot(now)
        result.update(support_start_s=start,support_end_s=end,accepted=reason is None,
                      reason=reason or 'accepted',measurement_log_sigma=math.sqrt(measurement_var) if measurement_var else None,
                      innovation_log=innovation,normalized_innovation=normalized,
                      fit=fit)
        return result


def window_observations(times, camera_positions, body_quaternions, t_body_camera,
                        imu_t_accel, config=None):
    """Consume only a completed 15s support and its available pose/IMU prefix.

    Input IMU columns [seconds,ax,ay,az], times absolute seconds. Availability
    is the first visual frame at/after the nominal window end. No data after
    that availability is passed to the fitter. Metric camera lever is retained.
    """
    c=config or ScaleConfig();t=np.asarray(times,dtype=float);p=np.asarray(camera_positions,dtype=float)
    r=np.asarray(body_quaternions,dtype=float);imu=np.asarray(imu_t_accel,dtype=float)
    if t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0) or p.shape!=(len(t),3) or r.shape!=(len(t),4):
        raise ValueError('Expected ordered visual samples and positions/quaternions')
    if imu.ndim!=2 or imu.shape[1]!=4 or np.any(np.diff(imu[:,0])<=0):raise ValueError('Expected ordered raw accel')
    if not all(np.isfinite(a).all() for a in (t,p,r,imu)):raise ValueError('Nonfinite measurements')
    origin=t[0];records=[];monitor=ScaleMonitor(c)
    for end in np.arange(c.window_s,t[-1]-origin+1e-7,c.period_s):
        start=end-c.window_s;k=int(np.searchsorted(t,origin+end));available=float(t[k]-origin)
        # Include one pre-start pose and IMU sample, solely to bracket the
        # boundary. End interpolation may not read beyond available time.
        lo=max(0,int(np.searchsorted(t,origin+start))-1)
        tt=t[lo:k+1];ii=imu[(imu[:,0]>=tt[0])&(imu[:,0]<=t[k])]
        fit=None
        try:
            A,b,mid=constraints(tt,p[lo:k+1],r[lo:k+1],t_body_camera,ii,c.integration_s)
            centers=mid+tt[0]-origin
            use=(centers>=start+c.integration_s-1e-7)&(centers<=end-c.integration_s+1e-7)
            if use.sum()>=6:
                fit=fit_scale(A[use],b[use],c.velocity_sigma,c.bias_sigma,c.gravity_sigma)
                fit['constraint_triplets']=int(use.sum())
        except ValueError as error:
            if 'Insufficient camera/IMU overlap' not in str(error):raise
        records.append(monitor.update(available,start,end,fit))
    return records


class ScaleSchedule:
    """Immutable replay of observations; age variance without future access."""
    def __init__(self,payload):
        if payload.get('schema')!=1 or payload.get('reference')!='uncorrected_frozen_stereo':
            raise ValueError('Expected explicitly uncorrected frozen-reference scale schedule')
        self.config=ScaleConfig(**payload['config']);self.records=payload['records']
        self.backend_mode=payload.get('backend_mode','joint_soft')
        if self.backend_mode not in ('joint_soft','fixed_mean_control'):
            raise ValueError('Unknown scale backend control')
        times=np.array([r['available_s'] for r in self.records],float)
        if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Unordered schedule')
        self.times=times

    def at(self,t):
        t=float(t)
        if not math.isfinite(t) or t<0:raise ValueError('Invalid replay time')
        k=int(np.searchsorted(self.times,t,side='right'))-1
        if k<0:return dict(apply=False,available_s=t,confidence=0.,fused_log_mean=0.,fused_log_sigma=0.)
        r=self.records[k]
        if not r['observed']:return dict(apply=False,available_s=t,confidence=0.,fused_log_mean=0.,fused_log_sigma=0.)
        dt=t-r['available_s'];v=r['conditional_log_sigma']**2+self.config.process_log_sigma_per_sqrt_s**2*dt+r['disagreement_log_sigma']**2
        base=self.config.stereo_reference_log_sigma**2
        packet=dict(apply=True,available_s=t,confidence=self.config.confidence_reference_log_sigma**2/(self.config.confidence_reference_log_sigma**2+v),
                    fused_log_mean=math.log(r['scale'])*base/(v+base),fused_log_sigma=math.sqrt(v*base/(v+base)),
                    age_s=r['age_s']+dt,source_window_end_s=r['support_end_s'])
        # Diagnostic isolation only: same observations/controller mean and
        # confidence, nearly fix the backend scalar to that mean. Not default.
        if self.backend_mode=='fixed_mean_control':packet['fused_log_sigma']=1e-4
        packet['backend_mode']=self.backend_mode
        return packet
