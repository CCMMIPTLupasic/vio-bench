"""CPU bounded-prefix experiment; never runs frontend inference or contacts a GPU."""
import argparse,hashlib,json,sys,time
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]));__package__='tools.joint_heading'
import numpy as np
from scipy import linalg
from scipy.spatial.transform import Rotation
from .config import Config
from .packet import load_packet
from .solver import solve
from .gyro import Gyro,heading,wrap,heading_noise_variance


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def heading_diagnostics(p,cfg,visual,joint):
    empty=dict(visual_heading_variance=None,gyro_heading_variance=None,reported_gyro_weight=None,observable_heading_fraction=0.)
    if joint is None or visual['covariance'] is None:return empty
    F=len(p.timestamps_s);Rbc=np.asarray(p.metadata['T_body_camera'])[:3,:3];up=p.metadata['up_world'];forward=p.metadata['forward_body']
    C=visual['covariance'];Jv=np.zeros(len(C));eps=1e-6
    k=F-2
    def visual_increment(correction):
        Rs=[]
        for i in (k,k+1):Rs.append(p.seed_Twc[i,:3,:3]@Rotation.from_rotvec(correction[i,:3]).as_matrix()@Rbc.T)
        return wrap(heading(Rs[1],up,forward)-heading(Rs[0],up,forward))
    for frame in (k,k+1):
        if frame==0:continue
        for axis in range(3):
            plus=visual['pose_corrections'].copy();minus=plus.copy();plus[frame,axis]+=eps;minus[frame,axis]-=eps
            Jv[6*(frame-1)+axis]=wrap(visual_increment(plus)-visual_increment(minus))/(2*eps)
    Sv=float(np.einsum('i,ij,j->',Jv,C,Jv,optimize=False))
    stream=Gyro(p.gyro_timestamps_s,p.gyro_omega_rad_s,cfg.gyro_max_gap_s,cfg.imu_time_offset_s)
    a,b=p.timestamps_s[-2:];bias=joint['bias'][k];gain=joint['gain'];Ri=joint['poses'][k,:3,:3];Rbi=Ri@Rbc.T
    def prediction(beta):
        delta,_=stream.integrate(a,b,beta[:3],beta[3]);return wrap(heading(Rbi@delta,up,forward)-heading(Rbi,up,forward))
    beta=np.r_[bias,gain];Jb=[]
    for d in np.eye(4):Jb.append(wrap(prediction(beta+d*eps)-prediction(beta-d*eps))/(2*eps))
    Jb=np.array(Jb);delta,_=stream.integrate(a,b,bias,gain)
    Sg=heading_noise_variance(Ri,delta,Rbc,up,forward,cfg.gyro_noise_density,cfg.rotation_floor_rad,b-a)
    if joint['mode'] in ('bias','bias_gain'):
        if joint['covariance'] is None:return dict(empty,visual_heading_variance=Sv)
        B=joint['bias_parameter_count'];ids=list(range(joint['calibration_start'],joint['calibration_start']+B))
        mapped=Jb[:3]@joint['bias_parameter_basis'][k]
        target=Jb[:3]@joint['calibration_common_basis']
        if joint['mode']=='bias_gain':ids.append(len(joint['covariance'])-1);mapped=np.r_[mapped,Jb[3]];target=np.r_[target,Jb[3]]
        Pb=joint['covariance'][np.ix_(ids,ids)];Sg+=float(np.einsum('i,ij,j->',mapped,Pb,mapped,optimize=False))
        scale=np.r_[np.full(joint['calibration_common_basis'].shape[1],cfg.bias_prior_sigma),[cfg.gain_prior_sigma] if joint['mode']=='bias_gain' else []]
        target=target*scale;ev,Q=linalg.eigh(joint['calibration_data_information']);valid=ev>max(cfg.min_calibration_information,ev[-1]*1e-8)
        fraction=float(np.sum((Q[:,valid].T@target)**2)/max(target@target,1e-30))
    else:fraction=1.
    if not np.isfinite([Sv,Sg]).all() or min(Sv,Sg)<=0:return empty
    return dict(visual_heading_variance=Sv,gyro_heading_variance=Sg,reported_gyro_weight=float(Sv/(Sv+Sg)),observable_heading_fraction=min(1.,max(0.,fraction)))


def run(packet,cfg,out,mode='bias',output_frame='camera'):
    if cfg.gyro_factor=='so3':raise ValueError('SO3 factors require metric_replay; scalar heading readiness is not valid for this model')
    out=Path(out)
    if out.exists():raise ValueError('Output exists; use a new experiment directory')
    if mode not in ('visual','fixed','bias','bias_gain') or output_frame not in ('camera','body'):raise ValueError('Invalid mode/frame')
    if len(packet.timestamps_s)>cfg.max_frames:raise ValueError('Input exceeds bounded reference frame limit; explicitly export a prefix')
    out.mkdir(parents=True);started=time.perf_counter();records=[];poses=[];motion=None;skipped=0
    frames=list(range(1,len(packet.timestamps_s),cfg.checkpoint_stride))
    if frames[-1]!=len(packet.timestamps_s)-1:frames.append(len(packet.timestamps_s)-1)
    for frame in frames:
        p=packet.prefix(frame);stamp=float(p.timestamps_s[-1]);base=dict(frame=frame,time_s=stamp,posterior_recycled=False)
        try:visual=solve(p,cfg,'visual')
        except (ValueError,np.linalg.LinAlgError) as e:
            records.append(dict(base,status='insufficient_visual_support',reason=str(e)));skipped+=1;continue
        if not visual['success']:
            records.append(dict(base,status='visual_optimizer_failed',reason=str(visual['message'])));skipped+=1;continue
        if visual['covariance'] is None:
            records.append(dict(base,status='weak_visual_geometry',reason=visual['covariance_status']));skipped+=1;continue
        movement=np.linalg.norm(visual['poses'][-1,:3,3]-visual['poses'][0,:3,3])>=cfg.motion_translation_m
        rotation=Rotation.from_matrix(visual['poses'][0,:3,:3].T@visual['poses'][-1,:3,:3]).magnitude()>=cfg.motion_rotation_rad
        if motion is None and (movement or rotation):motion=stamp
        elapsed=None if motion is None else stamp-motion;joint=None;joint_error=None
        if mode!='visual' and stamp>=float(packet.metadata.get('bias_prior_available_after_s',-1e300)):
            try:joint=solve(p,cfg,mode)
            except (ValueError,np.linalg.LinAlgError) as e:joint_error=str(e)
        try:diag=heading_diagnostics(p,cfg,visual,joint)
        except (ValueError,np.linalg.LinAlgError) as e:
            diag=dict(visual_heading_variance=None,gyro_heading_variance=None,reported_gyro_weight=None,observable_heading_fraction=0.);joint_error=str(e)
        ready=bool(joint is not None and joint['success'] and not joint['bounds_reached'] and diag['gyro_heading_variance'] is not None and
            diag['gyro_heading_variance']<=cfg.max_heading_sigma_rad**2 and diag['observable_heading_fraction']>=cfg.min_observable_heading_fraction)
        active=bool(mode!='visual' and elapsed is not None and elapsed>=cfg.warmup_s and ready)
        chosen=joint if active else visual;T=chosen['poses'][-1].copy()
        if output_frame=='body':T=T@np.linalg.inv(np.asarray(packet.metadata['T_body_camera']))
        poses.append(np.r_[stamp,T[:3,3],Rotation.from_matrix(T[:3,:3]).as_quat()])
        record=dict(base,status='done',output_source='joint' if active else 'visual',elapsed_since_motion_s=elapsed,
            stage='joint' if active else 'waiting_for_motion' if motion is None else 'visual_warmup' if elapsed<cfg.warmup_s else 'visual_readiness_fallback',
            effective_gyro_weight=diag['reported_gyro_weight'] if active else 0.,**diag,
            weight_semantics='independent-local-heading proxy only; joint raw factors determine poses, no posterior trajectory blend',
            shadow_success=bool(joint is not None and joint['success']),shadow_error=joint_error,
            shadow_message=str(joint['message']) if joint is not None else None,ready=ready,
            bias_rad_s=joint['bias'][-1].tolist() if joint is not None else list(cfg.bias_prior_mean),gain_error=joint['gain'] if joint is not None else cfg.gain_prior_mean,
            covariance_status=chosen['covariance_status'],calibration_data_rank=joint['calibration_data_rank'] if joint else 0,
            visual_points=visual['used_points'],points_without_birth_depth=visual['points_without_birth_depth'],nominal_confidence_rows=visual['nominal_confidence_rows'],
            max_gyro_time_used_s=joint['max_gyro_time_used_s'] if joint else None,CPU_s=visual['CPU_s']+(joint['CPU_s'] if joint else 0.))
        records.append(record)
    (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
    if not poses:raise ValueError('No valid prefix pose; diagnostics retained')
    np.savetxt(out/'traj_tum.txt',np.array(poses),fmt='%.10f')
    result=dict(schema=1,mode=mode,output_frame=output_frame,emitted_poses=len(poses),skipped_prefixes=skipped,motion_start_s=motion,
        joint_output_poses=sum(r.get('output_source')=='joint' for r in records),CPU_wall_s=time.perf_counter()-started,
        scope='bounded reference prefix BA, not full-route native VIO',GPU_jobs=0,GT_inputs=False,
        end_to_end_causal=False,causality_note='Factor availability enforced; source caches and visual seeds may contain future context.',config=cfg.as_dict())
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('input','config','out'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--mode',choices=('visual','fixed','bias','bias_gain'),default='bias');ap.add_argument('--output-frame',choices=('camera','body'),default='camera')
    a=ap.parse_args();cfg=Config.from_dict(json.loads(Path(a.config).read_text()));packet=load_packet(a.input)
    result=run(packet,cfg,a.out,a.mode,a.output_frame)
    receipt=dict(result,input_sha256=sha(a.input),config_sha256=sha(a.config),python=sys.version,code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')})
    (Path(a.out)/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False));print(json.dumps(result,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
