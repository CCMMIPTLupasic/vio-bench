"""CPU prototype: common poses/points/gyro bias and profiled target shifts.

The shifts are implicit radial-Huber nuisance variables; raw measurements,
registered depths and future tracker queries are never changed. This does not
model the full depth-map association error or qualify a native CUDA backend.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .config import Config
from .packet import load_packet
from .solver import solve


def run(packet,cfg,out,mode='bias',regularizer='track_l21'):
    out=Path(out)
    if out.exists():raise ValueError('New prototype output required')
    out.mkdir(parents=True)
    digest=hashlib.sha256(json.dumps(dict(packet.metadata),sort_keys=True,allow_nan=False).encode())
    for key,value in sorted(packet.data.items()):
        digest.update(json.dumps([key,value.dtype.str,value.shape]).encode());digest.update(value.tobytes(order='C'))
    protocol=dict(scope='CPU offline short-window pixel-error prototype, not full-route/native VIO',GPU_jobs=0,GT_inputs=False,
        packet_content_sha256=digest.hexdigest(),metadata=dict(packet.metadata),config=cfg.as_dict(),mode=mode,
        pixel_regularizer=regularizer,confidence_free=True,original_tracker_mutated=False,depth_resampled=False,
        correction_scope='Targets only; query component-Huber unchanged; registered depth likelihood unchanged',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False))
    result=solve(packet,cfg,mode,pixel_regularizer=regularizer,confidence_free=True)
    correction=result['track_correction'];T=result['poses']
    np.savez_compressed(out/'estimates.npz',timestamps_s=packet.timestamps_s,poses=T,bias=result['bias'],point_ids=result['point_ids'],points=result['points'])
    np.savetxt(out/'camera_traj_tum.txt',np.c_[packet.timestamps_s,T[:,:3,3],Rotation.from_matrix(T[:,:3,:3]).as_quat()],fmt='%.12f')
    if correction is not None:
        np.savez_compressed(out/'conditional_pixel_shifts.npz',**{k:v for k,v in correction.items() if isinstance(v,np.ndarray)})
    selected=['success','message','objective_before','objective_after','nfev','optimality','termination_status','jacobian_evaluations','used_points','used_observations','points_without_birth_depth','gyro_factors','gyro_residual_dimension','covariance_status','bounds_reached','calibration_data_rank','CPU_s','gain','pixel_regularizer','confidence_free']
    row={k:result[k] for k in selected};row.update(mode=mode,qualified=bool(result['success'] and not result['bounds_reached'] and result['covariance'] is not None),scope=protocol['scope'])
    if correction is not None:
        target=~packet.is_query[correction['rows']];delta=np.linalg.norm(correction['delta_px'][target],axis=1)
        row.update(target_observations=len(delta),nonzero_conditional_shifts=int(np.sum(delta>1e-8)),median_shift_px=float(np.median(delta)),max_shift_px=float(delta.max()),shifts_are_GT_errors=False,tracker_mutated=False,depth_resampled=False)
    (out/'summary.json').write_text(json.dumps(row,indent=2,allow_nan=False));(out/'complete.json').write_text(json.dumps(dict(qualified=row['qualified'],solver_finished=True)))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--mode',choices=['visual','fixed','bias'],default='bias');p.add_argument('--regularizer',choices=['component_huber','track_l21'],default='track_l21');a=p.parse_args()
    print(json.dumps(run(load_packet(a.input),Config.from_dict(json.loads(Path(a.config).read_text())),a.out,a.mode,a.regularizer),indent=2))


if __name__=='__main__':main()
