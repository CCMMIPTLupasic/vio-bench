"""Versioned experimental policies, deliberately separate from shared mechanisms."""
from dataclasses import dataclass, fields, asdict
import math


@dataclass(frozen=True)
class Config:
    warmup_s: float=7.
    pixel_sigma: float=1.5
    confidence_power: float=1.
    depth_confidence_power: float=1.
    confidence_min: float=0.
    confidence_mode: str='required'
    visual_factor: str='pixel_depth'
    gyro_factor: str='heading'
    metric_max_relative_rho_sigma: float=.25
    gyro_noise_density: float=.001
    rotation_floor_rad: float=.001
    gyro_max_gap_s: float=.03
    imu_time_offset_s: float=0.
    bias_prior_mean: tuple=(0.,0.,0.)
    bias_prior_sigma: float=.01
    bias_walk: float=.0001
    bias_model: str='random_walk'
    bias_rate_sigma: float=.0001
    bias_rate_walk: float=.0001
    bias_bound_rad_s: float=.1
    gain_prior_mean: float=0.
    gain_prior_sigma: float=.05
    gain_bound: float=.2
    motion_translation_m: float=.03
    motion_rotation_rad: float=.02
    min_points: int=6
    max_points: int=24
    max_frames: int=96
    max_nfev: int=40
    linear_tolerance: float=1e-10
    linear_max_iterations: int=500
    max_covariance_dimension: int=1200
    nominal_initial_depth_m: float=10.
    max_heading_sigma_rad: float=.1
    min_calibration_information: float=1e-6
    min_observable_heading_fraction: float=.8
    huber_sigma: float=3.
    z_min_m: float=.03
    covariance_rcond: float=1e-10
    checkpoint_stride: int=1

    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict) or set(value)-{f.name for f in fields(cls)}:raise ValueError('Unknown configuration keys')
        c=cls(**{**value,'bias_prior_mean':tuple(value.get('bias_prior_mean',(0.,0.,0.)))})
        for f in fields(c):
            v=getattr(c,f.name)
            if f.name in ('confidence_mode','bias_prior_mean','bias_model','visual_factor','gyro_factor'):continue
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Finite numeric '+f.name+' required')
            if f.name not in ('imu_time_offset_s','gain_prior_mean') and v<0:raise ValueError('Nonnegative '+f.name+' required')
        positive=('pixel_sigma','gyro_noise_density','rotation_floor_rad','gyro_max_gap_s','bias_prior_sigma','bias_walk','bias_rate_sigma','bias_rate_walk','metric_max_relative_rho_sigma','bias_bound_rad_s','gain_prior_sigma','gain_bound','nominal_initial_depth_m','max_heading_sigma_rad','huber_sigma','z_min_m','covariance_rcond','linear_tolerance')
        if any(getattr(c,k)<=0 for k in positive):raise ValueError('Positive noise, bounds and limits required')
        for key in ('min_points','max_points','max_frames','max_nfev','max_covariance_dimension','checkpoint_stride','linear_max_iterations'):
            if type(getattr(c,key)) is not int or getattr(c,key)<1:raise ValueError('Positive integer '+key+' required')
        if c.max_frames<2 or c.max_frames>256 or c.max_points>256 or c.min_points>c.max_points or c.max_covariance_dimension>4000:raise ValueError('Bounded reference limits exceeded')
        if c.linear_max_iterations>10000 or c.linear_tolerance>=1:raise ValueError('Invalid linear solve limits')
        if c.confidence_mode not in ('required','nominal') or not 0<=c.confidence_min<1:raise ValueError('Invalid confidence policy')
        if c.bias_model not in ('random_walk','constant','heading','smooth','dynamics'):raise ValueError('Unknown bias_model')
        if c.visual_factor not in ('pixel_depth','metric3d') or c.gyro_factor not in ('heading','so3'):raise ValueError('Unknown visual/gyro factor')
        if not 0<=c.min_observable_heading_fraction<=1:raise ValueError('Observable fraction must be in [0,1]')
        if len(c.bias_prior_mean)!=3 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in c.bias_prior_mean):raise ValueError('Three finite bias values required')
        if any(abs(v)>=c.bias_bound_rad_s for v in c.bias_prior_mean):raise ValueError('bias prior must be strictly inside the physical per-axis bound')
        if c.gain_bound>=.9 or abs(c.gain_prior_mean)>=c.gain_bound:raise ValueError('Positive bounded gyro gain required')
        return c

    def as_dict(self):return asdict(self)
