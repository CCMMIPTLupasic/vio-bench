"""Convert the qualified saved M3ED CPU-study format; GT/packet rotations excluded."""
import argparse,json,sys
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]));__package__='tools.joint_heading'
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .packet import save_packet
from .replay import sha


def convert(root,window,out,up_world,allow_nominal):
    root=Path(root);out=Path(out)
    if not allow_nominal:raise ValueError('Saved visibility-only study lacks confidence; explicitly allow nominal covariance')
    prefix=f'w{window}_';cfg=json.loads((root/'imu-sidecar.json').read_text());Tbc=np.asarray(cfg['T_imu_cam'],float)
    with np.load(root/'method-input.npz',allow_pickle=False) as z:
        # Explicit field list, never *_rotations, reference or evaluation arrays.
        keys=['query','tracks','visible','valid_query','source_rho','source_precision','target_rho','target_precision','timestamps']
        a={k:z[prefix+k].copy() for k in keys};K=z['K'].copy()
    t=a['timestamps'];visual=np.loadtxt(root/'visual.tum',ndmin=2)
    if t[0]<visual[0,0] or t[-1]>visual[-1,0]:raise ValueError('Visual seed does not cover packet')
    Rb=Slerp(visual[:,0],Rotation.from_quat(visual[:,4:8]))(t).as_matrix()
    centers=np.column_stack([np.interp(t,visual[:,0],visual[:,j]) for j in range(1,4)])
    T=np.tile(np.eye(4),(len(t),1,1));T[:,:3,:3]=Rb@Tbc[:3,:3];T[:,:3,3]=centers+np.einsum('nij,j->ni',Rb,Tbc[:3,3])
    T=np.linalg.inv(T[0])@T
    records=[]
    for pid,q in enumerate(a['query']):
        born=int(q[0])
        if not a['valid_query'][pid] or born<0 or born>=len(t):continue
        targets=[i for i in range(born+1,len(t)) if a['visible'][i,pid] and np.isfinite(a['tracks'][i,pid]).all()]
        if not targets:continue
        sr,sp=float(a['source_rho'][pid]),float(a['source_precision'][pid])
        if not np.isfinite([sr,sp]).all() or sr<=0 or sp<=0:sr=sp=0.
        records.append((born,pid,q[1:],sr,sp,True,float(t[born])))
        for i in targets:
            rho,pr=float(a['target_rho'][i,pid]),float(a['target_precision'][i,pid])
            if not np.isfinite([rho,pr]).all() or rho<=0 or pr<=0:rho=pr=0.
            records.append((i,pid,a['tracks'][i,pid],rho,pr,False,float(t[-1])))
    if not records:raise ValueError('No valid tracks')
    imu=np.loadtxt(root/'imu.csv',delimiter=',',ndmin=2)
    arrays=dict(timestamps_s=t,intrinsics=K,seed_Twc=T,obs_frame=np.array([r[0] for r in records]),point_ids=np.array([r[1] for r in records]),uv=np.array([r[2] for r in records]),rho=np.array([r[3] for r in records]),rho_precision=np.array([r[4] for r in records]),is_query=np.array([r[5] for r in records]),available_after_s=np.array([r[6] for r in records]),confidence=np.full(len(records),np.nan),gyro_timestamps_s=imu[:,0]*1e-9,gyro_omega_rad_s=imu[:,1:4])
    forward=Tbc[:3,:3]@np.array([0.,0.,1.]);forward/=np.linalg.norm(forward)
    meta=dict(schema='vio-bench.joint-heading.v1',pose_frame='camera',T_body_camera=Tbc.tolist(),up_world=list(up_world),forward_body=forward.tolist(),seed_provenance='saved final visual.tum, transformed to first camera gauge; not online seeds',confidence_provenance='absent in legacy cache; explicit nominal fallback only',end_to_end_causal=False,target_availability='full saved tracking window end',window=int(window),source_hashes={n:sha(root/n) for n in ('method-input.npz','visual.tum','imu.csv','imu-sidecar.json')})
    save_packet(out,arrays,meta)
    return dict(frames=len(t),observations=len(records),points=len(set(r[1] for r in records)),confidence_available=False,output=str(out),GT_inputs=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('root','out'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--window',type=int,required=True);ap.add_argument('--up-world',type=float,nargs=3,required=True)
    ap.add_argument('--allow-nominal-confidence',action='store_true');ap.add_argument('--config-out')
    a=ap.parse_args()
    if a.config_out and Path(a.config_out).exists():raise ValueError('Config output exists')
    result=convert(a.root,a.window,a.out,a.up_world,a.allow_nominal_confidence)
    if a.config_out:
        c=json.loads((Path(a.root)/'imu-sidecar.json').read_text())
        config=dict(confidence_mode='nominal',gyro_noise_density=c['gyro_density'],gyro_max_gap_s=c['max_gap_s'],imu_time_offset_s=c['time_offset_s'],bias_prior_mean=c['gyro_bias_rad_s'],bias_prior_sigma=c['gyro_bias_sigma'],bias_walk=c['noise']['gyro_bias_walk'],checkpoint_stride=12,max_nfev=80)
        Path(a.config_out).write_text(json.dumps(config,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
