"""One bounded offline raw-factor solve; no GT, inference, or online readiness."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .config import Config
from .packet import load_packet
from .solver import solve


def run_batch(packet,cfg,out,mode='bias'):
    out=Path(out)
    if out.exists():raise ValueError('New output directory required')
    out.mkdir(parents=True)
    digest=hashlib.sha256(json.dumps(dict(packet.metadata),sort_keys=True,allow_nan=False).encode())
    for key in sorted(packet.data):
        value=packet.data[key];digest.update(json.dumps([key,value.dtype.str,value.shape]).encode());digest.update(value.tobytes(order='C'))
    protocol=dict(scope='offline raw-factor window, not online/full-route VIO',GPU_jobs=0,GT_inputs=False,
        packet_content_sha256=digest.hexdigest(),
        learned_weights_loaded=False,config=cfg.as_dict(),mode=mode,metadata=dict(packet.metadata),
        covariance_scope='nominal joint GN; gyro measurement covariance frozen at initial bias/gain; no calibrated coverage claim',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False))
    r=solve(packet,cfg,mode)
    row={key:r[key] for key in ('success','message','objective_before','objective_after','nfev','used_points','used_observations','points_without_birth_depth','gyro_factors',
        'nominal_confidence_rows','metric_3d_observations','pixel_observations','gyro_residual_dimension','visual_factor','gyro_factor','gyro_noise_source','bias_dynamics_source',
        'covariance_status','bounds_reached','bias_model','bias_parameter_count','calibration_data_rank','gain','CPU_s')}
    row.update(scope=protocol['scope'],qualified=bool(r['success'] and not r['bounds_reached'] and r['covariance'] is not None))
    T=r['poses'];np.savez_compressed(out/'estimates.npz',timestamps_s=packet.timestamps_s,poses=T,bias=r['bias'],
        covariance=r['covariance'] if r['covariance'] is not None else np.empty((0,0)),point_ids=r['point_ids'],points=r['points'])
    np.savetxt(out/'traj_tum.txt',np.column_stack([packet.timestamps_s,T[:,:3,3],Rotation.from_matrix(T[:,:3,:3]).as_quat()]),fmt='%.12f')
    (out/'summary.json').write_text(json.dumps(row,indent=2,allow_nan=False))
    (out/'complete.json').write_text(json.dumps(dict(estimator_finished=True,qualified=row['qualified'])))
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=['visual','fixed','bias','bias_gain'],default='bias');a=p.parse_args()
    row=run_batch(load_packet(a.input),Config.from_dict(json.loads(Path(a.config).read_text())),a.out,a.mode);print(json.dumps(row,indent=2))


if __name__=='__main__':main()
