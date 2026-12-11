"""Strict data boundary. No GT, inference, torch, or automatic sensor calibration."""
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import numpy as np

REQUIRED=('timestamps_s','intrinsics','seed_Twc','obs_frame','point_ids','uv','rho','rho_precision',
          'is_query','available_after_s','confidence','gyro_timestamps_s','gyro_omega_rad_s')
OBS_OPTIONAL=('pixel_covariance','depth_gradient','depth_ambiguous')
INTERVALS=('bias_dynamics_A','bias_dynamics_c','bias_dynamics_Q','bias_dynamics_available_after_s')
OPTIONAL=OBS_OPTIONAL+INTERVALS+('gyro_measurement_Q',)
OBS=('obs_frame','point_ids','uv','rho','rho_precision','is_query','available_after_s','confidence')+OBS_OPTIONAL


def transform(T,label):
    T=np.asarray(T,float)
    if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1],atol=1e-8):raise ValueError('Invalid '+label)
    if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or abs(np.linalg.det(T[:3,:3])-1)>1e-5:raise ValueError('Nonrotation '+label)
    return T


@dataclass(frozen=True)
class Packet:
    data: dict
    metadata: dict

    def __getattr__(self,key):
        if key in self.data:return self.data[key]
        raise AttributeError(key)

    def prefix(self,frame):
        if not isinstance(frame,(int,np.integer)) or frame<0 or frame>=len(self.timestamps_s):raise ValueError('Invalid prefix frame')
        if self.timestamps_s[frame]+1e-9<self.metadata.get('offline_geometry_weighting_available_after_s',-np.inf):raise ValueError('Future offline geometry weights not yet available; use the original packet for earlier prefixes')
        mask=(self.obs_frame<=frame)&(self.available_after_s<=self.timestamps_s[frame]+1e-9)
        data={k:(v[mask] if k in OBS else v[:frame+1] if k in ('timestamps_s','seed_Twc') else v[:frame] if k in INTERVALS else v).copy() for k,v in self.data.items()}
        if 'bias_dynamics_available_after_s' in data and np.any(data['bias_dynamics_available_after_s']>self.timestamps_s[frame]+1e-9):raise ValueError('Future bias dynamics not yet available')
        # A late source query cannot be bypassed by an earlier target admission.
        query_ids=set(data['point_ids'][data['is_query']].tolist())
        mask=np.array([int(p) in query_ids for p in data['point_ids']],bool)
        for key in OBS:
            if key in data:data[key]=data[key][mask]
        for v in data.values():v.flags.writeable=False
        return Packet(MappingProxyType(data),self.metadata)


def validate(arrays,metadata):
    unknown=set(arrays)-set(REQUIRED)-set(OPTIONAL)
    if unknown:raise ValueError('Unknown packet fields: '+','.join(sorted(unknown)))
    if any(k not in arrays for k in REQUIRED):raise ValueError('Missing packet arrays')
    if metadata.get('schema')!='vio-bench.joint-heading.v1' or metadata.get('pose_frame')!='camera':raise ValueError('Explicit camera-world schema required')
    transform(metadata.get('T_body_camera'),'T_body_camera')
    for key in ('up_world','forward_body'):
        a=np.asarray(metadata.get(key),float)
        if a.shape!=(3,) or not np.isfinite(a).all() or abs(np.linalg.norm(a)-1)>1e-6:raise ValueError('Unit '+key+' required')
    for key in ('seed_provenance','confidence_provenance'):
        if not isinstance(metadata.get(key),str) or not metadata[key]:raise ValueError('Explicit '+key+' required')
    a={k:np.asarray(v).copy() for k,v in arrays.items()}
    for key in set(a)-{'obs_frame','point_ids','is_query','depth_ambiguous'}:
        a[key]=np.asarray(a[key],dtype=float)
    t=a['timestamps_s'];M=len(a['obs_frame']);F=len(t)
    if t.ndim!=1 or F<2 or not np.isfinite(t).all() or not (np.diff(t)>0).all():raise ValueError('Increasing finite camera times required')
    weight_time=metadata.get('offline_geometry_weighting_available_after_s')
    if weight_time is not None and (not isinstance(weight_time,(int,float)) or not np.isfinite(weight_time) or weight_time>t[-1]+1e-9):raise ValueError('Invalid geometry weight availability')
    K=a['intrinsics']
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):raise ValueError('Invalid pinhole intrinsics')
    if a['seed_Twc'].shape!=(F,4,4):raise ValueError('Pose shape mismatch')
    for T in a['seed_Twc']:transform(T,'seed_Twc')
    for key in ('obs_frame','point_ids'):
        v=a[key]
        if v.shape!=(M,) or v.dtype.kind not in 'iu' or np.any(v<0):raise ValueError('Nonnegative integer '+key+' required')
    if np.any(a['obs_frame']>=F) or len(set(zip(a['obs_frame'].tolist(),a['point_ids'].tolist())))!=M:raise ValueError('Duplicate/outside point frame')
    for key in ('rho','rho_precision','confidence','is_query','available_after_s'):
        if a[key].shape!=(M,):raise ValueError('Observation shape mismatch: '+key)
    if a['is_query'].dtype.kind!='b' or a['uv'].shape!=(M,2) or not np.isfinite(a['uv']).all():raise ValueError('Invalid query/UV arrays')
    pr=a['rho_precision'];valid=pr>0
    if not np.isfinite(pr).all() or np.any(pr<0) or not np.isfinite(a['rho'][valid]).all() or np.any(a['rho'][valid]<=0):raise ValueError('Invalid inverse-depth observation')
    c=a['confidence'];good=np.isfinite(c)
    if np.any((c[good]<0)|(c[good]>1)) or np.isinf(c).any():raise ValueError('Invalid confidence')
    available=a['available_after_s']
    if not np.isfinite(available).all() or np.any(available<t[a['obs_frame']]-1e-9):raise ValueError('Observation admitted before measurement')
    for pid in np.unique(a['point_ids']):
        mask=a['point_ids']==pid;q=np.flatnonzero(mask&a['is_query'])
        if len(q)!=1 or np.any(a['obs_frame'][mask]<a['obs_frame'][q[0]]):raise ValueError('Exactly one source query per point required')
    gt=a['gyro_timestamps_s'];w=a['gyro_omega_rad_s']
    if gt.ndim!=1 or len(gt)<2 or w.shape!=(len(gt),3) or not np.isfinite(gt).all() or not np.isfinite(w).all() or not (np.diff(gt)>0).all():raise ValueError('Invalid gyro time/rate arrays')
    from .metric_inertial import spd
    if any(key in a for key in INTERVALS):
        if not all(key in a for key in INTERVALS):raise ValueError('Complete bias dynamics fields required')
        if metadata.get('bias_dynamics_scope')!='conditional_affine_process' or not metadata.get('bias_dynamics_provenance'):raise ValueError('Explicit bias dynamics scope/provenance required')
        if a['bias_dynamics_A'].shape!=(F-1,3,3) or a['bias_dynamics_c'].shape!=(F-1,3) or not np.isfinite(np.r_[a['bias_dynamics_A'].ravel(),a['bias_dynamics_c'].ravel()]).all():raise ValueError('Finite interval dynamics required')
        spd(a['bias_dynamics_Q'],(F-1,3,3),'bias process density')
        available=a['bias_dynamics_available_after_s']
        if available.shape!=(F-1,) or not np.isfinite(available).all() or np.any(available<t[1:]-1e-9) or np.any(available>t[-1]+1e-9):raise ValueError('Invalid dynamics availability')
    if 'gyro_measurement_Q' in a:
        if metadata.get('gyro_covariance_scope')!='continuous_measurement_noise_density' or not metadata.get('gyro_covariance_provenance'):raise ValueError('Explicit gyro covariance scope/provenance required')
        spd(a['gyro_measurement_Q'],(len(gt),3,3),'gyro measurement density')
    if 'depth_gradient' in a and (a['depth_gradient'].shape!=(M,2) or not np.isfinite(a['depth_gradient']).all()):raise ValueError('Invalid depth gradient')
    if 'depth_ambiguous' in a and (a['depth_ambiguous'].shape!=(M,) or a['depth_ambiguous'].dtype.kind!='b'):raise ValueError('Invalid surface mask')
    if 'pixel_covariance' in a:
        C=a['pixel_covariance']
        if C.shape!=(M,2,2) or not np.isfinite(C).all() or not np.allclose(C,C.transpose(0,2,1)) or np.any(np.linalg.eigvalsh(C)<=0):raise ValueError('SPD pixel covariance required')
    for v in a.values():v.flags.writeable=False
    return Packet(MappingProxyType(a),MappingProxyType(json.loads(json.dumps(metadata))))


def load_packet(path):
    with np.load(path,allow_pickle=False) as z:
        if 'metadata_json' not in z:raise ValueError('Metadata required')
        metadata=json.loads(str(z['metadata_json'].item()))
        return validate({k:z[k] for k in z.files if k!='metadata_json'},metadata)


def save_packet(path,arrays,metadata):
    path=Path(path)
    if path.exists():raise ValueError('Output exists')
    packet=validate(arrays,metadata);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:np.savez_compressed(f,**packet.data,metadata_json=np.array(json.dumps(dict(packet.metadata))))
