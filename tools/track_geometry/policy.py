"""Versioned experimental reliability policy; not a confidence calibration."""
from dataclasses import dataclass,asdict,fields
import math


@dataclass(frozen=True)
class Policy:
    folds: int=3
    spatial_cell_px: int=32
    seed: int=0
    min_past: int=3
    min_baseline_m: float=.03
    max_prediction_sigma_px: float=10.
    min_other_points: int=12
    ransac_trials: int=32
    ransac_threshold: float=3.
    min_parallax_rad: float=.002
    student_df: float=4.
    min_precision: float=.05
    max_frames: int=96
    max_observations: int=8192

    def __post_init__(self):
        limits={'folds':(2,5),'spatial_cell_px':(8,256),'seed':(0,1000000),'min_past':(3,12),
            'min_other_points':(8,128),'ransac_trials':(8,256),'max_frames':(4,96),'max_observations':(1,32768)}
        for key,(a,b) in limits.items():
            if type(getattr(self,key)) is not int or not a<=getattr(self,key)<=b:raise ValueError('Invalid '+key)
        for key in ('min_baseline_m','max_prediction_sigma_px','ransac_threshold','min_parallax_rad','student_df','min_precision'):
            value=getattr(self,key)
            if isinstance(value,bool) or not math.isfinite(value) or value<=0:raise ValueError('Positive finite '+key+' required')
        if self.student_df<=2 or self.min_precision>1:raise ValueError('Invalid Student-t precision policy')

    @classmethod
    def from_dict(cls,value):
        if set(value)-{f.name for f in fields(cls)}:raise ValueError('Unknown geometry policy option')
        return cls(**value)

    def as_dict(self):return asdict(self)


def precision_weight(chi,policy):
    if chi is None:return 1.
    if not math.isfinite(chi) or chi<0:raise ValueError('Finite nonnegative innovation required')
    return min(1.,max(policy.min_precision,(policy.student_df+2)/(policy.student_df+chi)))
