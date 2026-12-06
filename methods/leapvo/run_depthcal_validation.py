"""One user-requested tunnel validation of the frozen Rosario depth calibration.

CPU scale fit first; smoke/full cached stereo BA afterwards. No GT enters fit or
inference. New grant and ledger, no reuse of an expired night authorization.
"""
import argparse,json,math,os,sys,time,traceback,zipfile,shutil
from pathlib import Path
from datetime import datetime,timezone
from run_frontend_batch import sha,run_child
from run_imu_batch import ready_small_cached_job
ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--grant',type=Path,required=True);a=p.parse_args()
    grant=json.loads(a.grant.read_text())
    if grant.get('experiment_kind')!='ctsp_fixed_imu_depthcal_tunnel' or grant.get('dataset')!='m3ed/tree_tunnel':raise ValueError('Wrong registered scope')
    cap=grant['agent_safety_ceiling_s']
    if not 0<cap<=300:raise ValueError('Unexpected safety ceiling')
    os.umask(0o007);a.work.mkdir(parents=True,exist_ok=True)
    if (a.work/'ledger.json').exists() or (a.work/'inflight.json').exists():raise ValueError('Existing attempt: reconcile before retry')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    from clearml import Task
    import numpy as np,yaml
    from scipy.spatial.transform import Rotation
    from inertial_scale import constraints,fit_scale
    from run_upstream import verify_upstream,WEIGHTS
    prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel')
    source=a.assets/'runs-detba/m3ed/full/cotracker_superpoint'
    leap=a.assets.parent/'leapvo';weights=a.assets.parent/'weights/leap_kernel.pth';verify_upstream(leap)
    if sha(weights)!=WEIGHTS:raise ValueError('Wrong pinned LEAP weights')
    files=sorted(set([f for folder in ('methods/leapvo','eval','landmarks') for f in (ROOT/folder).glob('*.py')]+[ROOT/'methods/leapvo/IMU_INTEGRATION.md']))
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    sources=a.work/'source_code.zip'
    with zipfile.ZipFile(sources,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,str(f.relative_to(ROOT)))
    provenance=dict(grant=grant,source_sha256=hashes,upstream='7667cf31acc62e27e9278940ce093c6fc95b952a',runtime='Frozen code-imu-followup-20261106, identical to Rosario depthcal trial; only new launcher',source_CTSP_task=(source/'clearml_task_id.txt').read_text().strip(),python=sys.version,BLAS={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    (a.work/'provenance.json').write_text(json.dumps(provenance,indent=2))
    fitout=a.work/'fit';fitout.mkdir();task=Task.init(project_name='vio-bench',task_name='leapvo/m3ed/tree_tunnel/depthcal_first20_fit_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','HIG-115','fixed-IMU-depthcal','review-draft']);(fitout/'clearml_task_id.txt').write_text(task.id)
    setup=dict(provenance=provenance,kg_exp_id='exp/leapvo-depthcal-tunnel-20261107-fit',calibration_seconds=20,interval_s=1,velocity_sigma_mps=.05,bias_sigma_mps2=.2,gravity_sigma_mps2=.02,GT='not read during fit',pose_input='Offline stereo full-trajectory smoothing; prefix fit is NOT causal initialization',gyro='Not integrated in fit; visual orientations fixed',IMU='Raw accelerometer, constant body bias; nominal Gaussian priors; no learned IMU module')
    task.connect(setup);(fitout/'setup.json').write_text(json.dumps(setup,indent=2));failure=None
    try:
        imu_path=prep/'mav0/imu0/data.csv';I=yaml.safe_load((prep/'intrinsics.yaml').read_text());est=np.loadtxt(source/'traj_tum.txt');imu=np.loadtxt(imu_path,delimiter=',',comments='#')
        imu=imu[np.isfinite(imu).all(1)];imu=imu[np.r_[True,np.diff(imu[:,0])>0]]
        if np.any(np.diff(est[:,0])<=0) or not np.isfinite(est).all():raise ValueError('Invalid visual timestamps/poses')
        measured=np.column_stack([imu[:,0]/1e9,imu[:,4:7]]);norm=float(np.median(np.linalg.norm(measured[:,1:],axis=1)))
        if not 7<norm<13:raise ValueError('Accelerometer units need audit')
        R=Rotation.from_quat(est[:,4:8]);tbc=np.asarray(I['T_imu_rect'])[:3,3];pc=est[:,1:4]+R.apply(tbc)
        A,b,mid=constraints(est[:,0],pc,est[:,4:8],tbc,measured,1.);mask=mid<19.
        if mask.sum()<6:raise ValueError('Insufficient prefix constraints')
        fit=fit_scale(A[mask],b[mask]);fit['constraint_triplets']=int(mask.sum())
        if not fit['success'] or fit['at_scale_bound'] or not .5<=fit['scale']<=2:raise ValueError('Invalid scale fit; no GPU launch')
        delta=abs(fit['scale']-grant['previous_first20_scale'])
        if delta>1e-8:raise ValueError('Frozen fit does not reproduce previous result: '+str(delta))
        fit.update(dataset='m3ed/tree_tunnel',calibration_seconds=20,interval_s=1,median_acceleration_norm_mps2=norm,previous_fit_scale_difference=delta,GT_used=False,source_sha256={str(p):sha(p) for p in (source/'traj_tum.txt',imu_path,prep/'intrinsics.yaml')},torch_imported='torch' in sys.modules)
        assert not fit['torch_imported'];(fitout/'fit.json').write_text(json.dumps(fit,indent=2));np.savez_compressed(fitout/'constraints.npz',A=A[mask],b=b[mask],mid=mid[mask])
        for k in ('scale','bias_norm','gravity_norm','scale_excitation_fraction','data_only_scale_sigma_proxy'):task.get_logger().report_single_value(k,fit[k])
        print('CPU_FIT_DONE',json.dumps(fit),flush=True)
    except BaseException as e:failure=e;(fitout/'error.txt').write_text(traceback.format_exc())
    finally:
        task.upload_artifact('source_code.zip',artifact_object=str(sources))
        for f in fitout.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);fit_tid=task.id;task.close()
        if failure:Task.get_task(task_id=fit_tid).mark_failed(force=True,status_reason=str(failure)[:150])
    if failure:raise failure
    spent=0.;ledger=[];inflight=a.work/'inflight.json'
    for stage in ('smoke','full'):
        out=a.work/stage;out.mkdir();source_stage=a.assets/'runs-detba/m3ed'/stage/'cotracker_superpoint'
        command=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(leap),'--weights',str(weights),'--asl',str(prep),'--out',str(out),'--mode','stereo','--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0','--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common','--points-in',str(source_stage/'query_points'),'--cache-in',str(source_stage/'track_cache'),'--stereo-depth-scale',str(fit['scale']),'--cuda-memory-limit-mib','1024']
        if stage=='smoke':command+=['--max-frames','40']
        task=Task.init(project_name='vio-bench',task_name='leapvo/m3ed/tree_tunnel/depthcal_stereo_'+stage+'_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);task.add_tags(['ssh-5060ti','frozen-ctsp','fixed-IMU-depthcal',stage,'HIG-115','review-draft']);(out/'clearml_task_id.txt').write_text(task.id)
        setup=dict(provenance=provenance,kg_exp_id='exp/leapvo-depthcal-tunnel-20261107-'+stage,command=command,scale_fit=fit,fit_task_id=fit_tid,inputs=json.loads((prep/'PREP_COMPLETE.json').read_text()),no_joint_IMU_factor=True,resource='Cached-only, no NN calls, allocator1024MiB; wait for free>=3072MiB; shared GPU timing',evaluation='Same metric SE3 APE+lever and 3s chord speed, GT only after inference; coverage1 required full')
        (out/'setup.json').write_text(json.dumps(setup,indent=2));task.connect(setup);task.upload_artifact('source_code.zip',artifact_object=str(sources))
        for n in ('intrinsics.yaml','lever.yaml'):
            if (prep/n).exists():shutil.copy2(prep/n,out/n)
        status='failed';error=None;elapsed=0.
        try:
            snapshot=ready_small_cached_job(time.monotonic()+600,a.work/'STOP',1024);task.connect(snapshot,name='resource_snapshot')
            print('GPU_START',stage,'remaining_s',cap-spent,flush=True)
            rc,elapsed,reason=run_child(command,out,cap-spent,inflight,spent);spent+=elapsed
            if rc:raise RuntimeError(f'Child exit {rc}: {reason}')
            from score_frontend import evaluate
            m=evaluate(prep,out,'m3ed');stats=json.loads((out/'run_stats.json').read_text())
            if stage=='full' and m['coverage']!=1:raise ValueError('Full coverage incomplete')
            if stats['frontend']['tracker_calls']!=0 or stats['joint_imu'] is not None:raise ValueError('Unexpected neural inference or joint IMU')
            if stats['stereo_depth_scale']!=fit['scale']:raise ValueError('Scale not applied')
            for k in ('ape_se3_rmse_m','coverage','n_gt_matched'):task.get_logger().report_single_value(k,m[k])
            for k,v in m.get('speed',{}).get('3s',{}).items():
                if math.isfinite(v):task.get_logger().report_single_value('speed3_'+k,v)
            task.get_logger().report_single_value('child_wall_s',elapsed);status='done';print('GPU_DONE',stage,elapsed,json.dumps(m),flush=True)
        except BaseException as e:error=str(e);(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
        finally:
            for f in out.iterdir():
                if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
            task.flush(wait_for_uploads=True)
            if status=='done' and not {'setup.json','run_stats.json','metrics.json','traj_tum.txt'}<=set(Task.get_task(task_id=task.id).artifacts):status='failed';error='Required upload missing'
            tid=task.id;task.close()
            if status=='failed':Task.get_task(task_id=tid).mark_failed(force=True,status_reason=error or 'failed')
            ledger.append(dict(stage=stage,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_child_wall_s_cumulative=spent,error=error));(a.work/'ledger.json').write_text(json.dumps(ledger,indent=2))
            if inflight.exists():inflight.unlink()
        if status!='done':raise SystemExit(1)
    print('VALIDATION_FINISHED',json.dumps(dict(spent_s=spent,cap_s=cap)),flush=True)

if __name__=='__main__':main()
