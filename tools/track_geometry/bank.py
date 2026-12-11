"""Immutable packet associations and availability for offline score replay."""
import hashlib,json
from pathlib import Path
import numpy as np
from tools.joint_heading.config import Config
from tools.joint_heading.geometry import pixel_covariance
from tools.joint_heading.packet import validate

ARRAYS=('obs_frame','point_ids','raw_uv','available_after_s','multiview','gyro','combined')
POLICY_KEYS=('pixel_sigma','confidence_power','confidence_mode','confidence_min','depth_confidence_power')


def packet_hash(packet):
    digest=hashlib.sha256(json.dumps(dict(packet.metadata),sort_keys=True,allow_nan=False).encode())
    for key in sorted(packet.data):
        v=packet.data[key];digest.update(json.dumps([key,v.dtype.str,v.shape]).encode());digest.update(v.tobytes(order='C'))
    return digest.hexdigest()


def make_bank(packet,multiview,gyro,*,metadata=None,base_config=None):
    M=len(packet.uv);q2=np.asarray(multiview,float);q3=np.asarray(gyro,float);cfg=base_config or Config()
    seed_time=packet.metadata.get('seed_available_after_s',float(packet.timestamps_s[-1]))
    if isinstance(seed_time,bool) or not isinstance(seed_time,(int,float)) or not np.isfinite(seed_time):raise ValueError('Finite seed availability required')
    prediction_time=max(float(packet.timestamps_s[-1]),float(seed_time))
    for q in (q2,q3):
        if q.shape!=(M,) or not np.isfinite(q).all() or np.any(q<=0) or np.any(q>1) or np.any(q[packet.is_query]!=1):raise ValueError('Positive bounded target-only precision multipliers required')
    meta=dict(metadata or {},schema='vio-bench.track-geometry.v1',packet_content_sha256=packet_hash(packet),
        prediction_time_s=prediction_time,combination='min, not independent probability product',
        observation_policy={key:getattr(cfg,key) for key in POLICY_KEYS})
    return dict(metadata=meta,obs_frame=packet.obs_frame.copy(),point_ids=packet.point_ids.copy(),raw_uv=packet.uv.copy(),
        available_after_s=np.maximum(packet.available_after_s,prediction_time),multiview=q2.copy(),gyro=q3.copy(),combined=np.minimum(q2,q3))


def validate_bank(bank):
    if set(bank)!=set(ARRAYS)|{'metadata'} or bank['metadata'].get('schema')!='vio-bench.track-geometry.v1':raise ValueError('Strict score-bank schema required')
    M=len(bank['point_ids']);meta=bank['metadata'];time=meta.get('prediction_time_s')
    if not isinstance(time,(int,float)) or not np.isfinite(time):raise ValueError('Finite prediction availability required')
    if bank['obs_frame'].shape!=(M,) or bank['raw_uv'].shape!=(M,2) or bank['available_after_s'].shape!=(M,) or not np.isfinite(bank['raw_uv']).all() or not np.isfinite(bank['available_after_s']).all() or np.any(bank['available_after_s']<time-1e-9):raise ValueError('Invalid score associations/availability')
    for key in ('multiview','gyro','combined'):
        q=bank[key]
        if q.shape!=(M,) or not np.isfinite(q).all() or np.any(q<=0) or np.any(q>1):raise ValueError('Invalid score precision')
    if not np.array_equal(bank['combined'],np.minimum(bank['multiview'],bank['gyro'])):raise ValueError('Combined score policy mismatch')
    return bank


def save_bank(path,bank):
    validate_bank(bank);path=Path(path)
    with path.open('xb') as f:np.savez_compressed(f,**{key:bank[key] for key in ARRAYS},metadata_json=np.array(json.dumps(bank['metadata'],allow_nan=False)))


def load_bank(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(ARRAYS)|{'metadata_json'}:raise ValueError('Unknown score bank fields')
        bank={key:z[key].copy() for key in ARRAYS};bank['metadata']=json.loads(str(z['metadata_json']))
    validate_bank(bank)
    for key in ARRAYS:bank[key].flags.writeable=False
    return bank


def apply_bank(packet,bank,variant,cfg,*,at_time_s):
    validate_bank(bank)
    if variant not in ('multiview','gyro','combined') or not np.isfinite(at_time_s):raise ValueError('Explicit finite replay policy/time required')
    if bank['metadata']['packet_content_sha256']!=packet_hash(packet):raise ValueError('Wrong packet for score bank')
    if any(not np.array_equal(bank[key],getattr(packet,pkey)) for key,pkey in [('obs_frame','obs_frame'),('point_ids','point_ids'),('raw_uv','uv')]):raise ValueError('Score association mismatch')
    if bank['metadata']['observation_policy']!={key:getattr(cfg,key) for key in POLICY_KEYS}:raise ValueError('Baseline observation policy mismatch')
    q=bank[variant].copy();q[bank['available_after_s']>at_time_s+1e-9]=1.
    if np.any(q[packet.is_query]!=1):raise ValueError('Source query cannot be reweighted')
    arrays={key:value.copy() for key,value in packet.data.items()};meta=dict(packet.metadata)
    if np.any(q<1):
        Cs=[]
        for i in range(len(q)):
            C=pixel_covariance(packet.data['pixel_covariance'][i] if 'pixel_covariance' in packet.data else None,
                packet.confidence[i],cfg.pixel_sigma,cfg.confidence_power,cfg.confidence_mode,bool(packet.is_query[i]))
            Cs.append((C if C is not None else np.eye(2)*cfg.pixel_sigma**2)/q[i])
        arrays['pixel_covariance']=np.array(Cs);arrays['rho_precision']*=q
        meta.update(offline_geometry_weighting_available_after_s=float(np.max(bank['available_after_s'][q<1])),
            geometry_precision_policy=variant,geometry_source_packet_sha256=bank['metadata']['packet_content_sha256'],
            geometry_precision_semantics='target observation information multiplier, not calibrated CT3 confidence')
    return validate(arrays,meta)
