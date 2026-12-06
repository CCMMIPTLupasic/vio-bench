"""User-authorized full IMU comparison, frozen CT3/SP tracks, serialized GPU.

One ClearML task per dataset/stage; no tracker inference or source mutation.
Budget is an agent-chosen safety ceiling for the explicit full-run request,
separate from the completed cadence grant. Preserve failed attempts and stop.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
import subprocess
from datetime import datetime,timezone
from run_frontend_batch import sha,ready_gpu,run_child

ROOT=Path(__file__).resolve().parents[2]


def ready_small_cached_job(deadline,stopfile,limit_mib):
    """Cached BA only: leave >=2 GiB headroom beyond a <=1 GiB allocator cap.

    CUDA contexts/native allocations are outside PyTorch's cap. Foreign work
    is retained, and timing is explicitly not an isolated performance measure.
    """
    if not 128<=limit_mib<=1024:raise ValueError('Invalid small cached-job memory limit')
    while True:
        if stopfile.exists():raise RuntimeError('STOP requested before GPU launch')
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
        if free>=limit_mib+2048:return dict(free_mib=free,foreign_pids=pids,allocator_cap_mib=limit_mib,shared_GPU=True)
        if time.monotonic()>deadline:raise TimeoutError('Not enough GPU memory for bounded cached BA')
        time.sleep(10)


def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--grant',type=Path,required=True)
    p.add_argument('--wait-minutes',type=float,default=45)
    p.add_argument('--shared-cache',action='store_true')
    p.add_argument('--previous-ledger',type=Path)
    p.add_argument('--repeat-smoke',action='store_true',help='Recheck technical runtime revision once per dataset')
    p.add_argument('--smoke-reference-work',type=Path)
    p.add_argument('--calibration-control',action='store_true')
    p.add_argument('--backend-mode',choices=('stereo','stereo_imu'),default='stereo_imu')
    p.add_argument('--stereo-depth-scale',type=float,default=1.)
    p.add_argument('--imu-start-seconds',type=float,default=0.)
    p.add_argument('--only-dataset',choices=('rosario','m3ed'))
    p.add_argument('--full-only',action='store_true')
    a=p.parse_args()
    grant=json.loads(a.grant.read_text())
    if grant.get('user_instruction')!='запусти полный прогон' or grant.get('scope')!='Rosario sequence03 and M3ED tree_tunnel, frozen CT3/SP, stereo_imu':
        raise ValueError('Wrong explicit run scope')
    budget=grant['agent_safety_ceiling_s']
    if budget!=1800:raise ValueError('Unexpected safety ceiling')
    if a.calibration_control:
        if not grant.get('depth_calibration_control') or not grant.get('night_instruction') or a.stereo_depth_scale!=grant.get('fixed_stereo_depth_scale'):
            raise ValueError('Depth calibration control is not within the written night scope')
    elif a.backend_mode!='stereo_imu' or a.stereo_depth_scale!=1.:
        raise ValueError('Nondefault mode/scale requires the registered calibration control')
    if a.imu_start_seconds:
        if not grant.get('delayed_IMU_control') or a.imu_start_seconds!=20. or a.only_dataset!='m3ed' or a.backend_mode!='stereo_imu':
            raise ValueError('Delayed IMU control restricted to the registered M3ED 20s initializer test')
    elif a.only_dataset and not a.calibration_control:raise ValueError('Dataset restriction requires a registered control')
    a.work.mkdir(parents=True,exist_ok=True);os.umask(0o007)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    from clearml import Task
    import numpy as np
    from run_upstream import verify_upstream,WEIGHTS
    verify_upstream(a.assets.parent/'leapvo')
    weights=a.assets.parent/'weights/leap_kernel.pth'
    if sha(weights)!=WEIGHTS:raise ValueError('Wrong pinned LEAP weights')
    ledger_path=a.work/'ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else (
        json.loads(a.previous_ledger.read_text()) if a.previous_ledger else [])
    spent=max([r['gpu_wall_s_cumulative'] for r in ledger]+[0.]);inflight=a.work/'inflight.json'
    if inflight.exists():raise RuntimeError('Interrupted child must be reconciled before resume')
    files=[ROOT/'methods/leapvo'/n for n in ('run_imu_batch.py','run_frontend_batch.py','run_upstream.py','leap_stereo.py',
        'frontends.py','depth_policy.py','depth_calibration.py','ba_audit.py','score_frontend.py','imu_factor_reference.py','imu_preintegration.py','joint_imu.py','IMU_INTEGRATION.md')]
    files+=[ROOT/n for n in ('eval/speed_eval.py','eval/camera_shape_eval.py','landmarks/flowcache.py','landmarks/cams.py')]
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    for stage in (('full',) if a.full_only else ('smoke','full')):
      for ds,seq in [('rosario','sequence03'),('m3ed','tree_tunnel')]:
        if a.only_dataset and a.only_dataset!=ds:continue
        if a.calibration_control and ds!='rosario':continue
        label='warmup20_stereo_imu' if a.imu_start_seconds else ('depthcal_'+a.backend_mode if a.calibration_control else 'stereo_imu_v1')
        if grant.get('job_suffix'):label+='_'+grant['job_suffix']
        key=f'{ds}/{stage}/{label}'
        runtime_revision=grant.get('runtime_revision_id','active-window-blas1')
        if any(r['key']==key and r['status']=='done' and
               (not (a.repeat_smoke and stage=='smoke') or r.get('runtime_revision')==runtime_revision) for r in ledger):continue
        if budget-spent<30:raise RuntimeError('IMU safety budget exhausted; no new child')
        deadline_s=(datetime.fromisoformat(grant['night_deadline_utc'])-datetime.now(timezone.utc)).total_seconds() if grant.get('night_deadline_utc') else budget
        if deadline_s<30:raise RuntimeError('Night execution window finished; no new child')
        source=a.assets/'runs-detba'/ds/stage/'cotracker_superpoint'
        baseline=a.assets/'runs-detba'/ds/'full/cache_identity'
        if json.loads((baseline/'metrics.json').read_text()).get('cache_position_max_abs_m',math.inf)>.001:
            raise ValueError('Cached frontend parity must already be verified')
        prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq
        cfgpath=a.work/'configs'/f'{ds}.yaml';out=a.work/ds/stage/label
        if out.exists():
            attempt=1
            while out.with_name(out.name+f'-attempt{attempt}').exists():attempt+=1
            out.rename(out.with_name(out.name+f'-attempt{attempt}'))
        out.mkdir(parents=True)
        command=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),
            '--leap',str(a.assets.parent/'leapvo'),'--weights',str(weights),
            '--asl',str(prep),'--out',str(out),'--mode',a.backend_mode,
            '--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0',
            '--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common',
            '--points-in',str(source/'query_points'),'--cache-in',str(source/'track_cache')]
        if a.backend_mode=='stereo_imu':command+=['--imu-config',str(cfgpath)]
        if a.imu_start_seconds:command+=['--imu-start-seconds',str(a.imu_start_seconds)]
        if a.calibration_control:command+=['--stereo-depth-scale',str(a.stereo_depth_scale)]
        if stage=='smoke':command+=['--max-frames','40']
        if a.shared_cache:command+=['--cuda-memory-limit-mib','1024']
        task=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/{seq}/ctsp_{label}_{stage}_20261106',
            reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
        task.add_tags(['HIG-115','ssh-5060ti','joint-imu-v1','frozen-ctsp',stage,'nominal-IMU-noise','review-draft'])
        (out/'clearml_task_id.txt').write_text(task.id)
        setup=dict(command=command,grant=grant,source_hashes=hashes,IMU_config=cfgpath.read_text() if a.backend_mode=='stereo_imu' else None,
            BLAS_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            runtime_revision=runtime_revision,
            smoke_reference_work=str(a.smoke_reference_work) if a.smoke_reference_work else None,
            resource_policy='Cached-only shared GPU, allocator cap1024MiB, free>=3072MiB; timing not isolated' if a.shared_cache else 'Wait until no foreign GPU process',
            source_CTSP_task=(source/'clearml_task_id.txt').read_text().strip(),source_inputs=json.loads((prep/'PREP_COMPLETE.json').read_text()),
            kg_exp_id=(f'exp/leapvo-imu-sphere-20261106-m3ed-{stage}' if grant.get('job_suffix')=='sphere' else (f'exp/leapvo-imu-warmup-20261106-m3ed-{stage}' if a.imu_start_seconds else (f'exp/leapvo-imu-depthcal-20261106-{label}-{stage}' if a.calibration_control else f'exp/leapvo-imu-v1-20261106-{ds}-{stage}'))),evaluation='same metric SE3 APE and 3s chord speed; GT only after inference',
            code='CPU verified v1, conditional past visual poses; IMU-only auxiliary marginalization',
            IMU_noise_status='Nominal untuned starting values, not measured dataset calibration',
            initialization='first .2s specific force direction in initial visual world; zero v/bias, broad priors; stationarity unverified')
        (out/'setup.json').write_text(json.dumps(setup,indent=2));task.connect(setup)
        for name in ('intrinsics.yaml','lever.yaml'):
            if (prep/name).exists():shutil.copy2(prep/name,out/name)
        with zipfile.ZipFile(out/'source_code.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in files:z.write(f,str(f.relative_to(ROOT)))
        status='failed';error=None;elapsed=0.;metrics=None
        try:
            print('IMU_WAIT_GPU',key,flush=True)
            if a.shared_cache:
                snapshot=ready_small_cached_job(time.monotonic()+a.wait_minutes*60,a.work/'STOP',1024)
                task.connect(snapshot,name='resource_snapshot')
            else:ready_gpu(time.monotonic()+a.wait_minutes*60,a.work/'STOP')
            print('IMU_GPU_START',key,'remaining_s',budget-spent,flush=True)
            if grant.get('night_deadline_utc'):
                deadline_s=(datetime.fromisoformat(grant['night_deadline_utc'])-datetime.now(timezone.utc)).total_seconds()
                if deadline_s<30:raise RuntimeError('Night deadline reached while waiting; no GPU child')
            rc,elapsed,reason=run_child(command,out,min(budget-spent,deadline_s),inflight,spent);spent+=elapsed
            if rc:raise RuntimeError(f'Child exit {rc}: {reason}; see process.log')
            from score_frontend import evaluate
            metrics=evaluate(prep,out,ds)
            if stage=='smoke' and a.smoke_reference_work:
                reference=np.loadtxt(a.smoke_reference_work/ds/stage/'stereo_imu_v1/traj_tum.txt')
                current=np.loadtxt(out/'traj_tum.txt')
                if reference.shape!=current.shape or not np.array_equal(reference[:,0],current[:,0]):raise ValueError('Runtime smoke timestamps changed')
                difference=float(np.max(np.abs(reference[:,1:4]-current[:,1:4])))
                metrics['runtime_reference_max_abs_xyz_m']=difference
                (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
                if difference>1e-4:raise ValueError(f'Runtime-only change affected trajectory: {difference}m')
            if stage=='full' and metrics['coverage']!=1.:raise ValueError('Full trajectory coverage incomplete')
            stats=json.loads((out/'run_stats.json').read_text())
            if a.backend_mode=='stereo_imu' and (not stats.get('joint_imu') or stats['joint_imu']['steps']<=0):raise ValueError('IMU factor never executed')
            if stats['frontend']['tracker_calls']!=0:raise ValueError('Frozen-cache experiment ran tracker inference')
            if a.backend_mode=='stereo_imu':
                imu=np.load(out/'imu_state.npz')
                if not all(np.isfinite(imu[k]).all() for k in ('velocity_world','bias_ba_bg','gravity_world')):raise ValueError('Nonfinite IMU state')
            logger=task.get_logger()
            for k in ('ape_se3_rmse_m','coverage','n_gt_matched'):
                logger.report_single_value(k,metrics[k])
            for k,v in metrics.get('speed',{}).get('3s',{}).items():
                if math.isfinite(v):logger.report_single_value('speed3_'+k,v)
            for k in ('t_ba_s','s_per_frame','max_mem_gb'):logger.report_single_value(k,stats[k])
            logger.report_single_value('child_wall_s',elapsed);logger.report_single_value('IMU_series_child_wall_s',spent)
            # Downsample display only; raw per-iteration state is kept in artifact.
            traces=[json.loads(x) for x in (out/'imu_iterations.jsonl').read_text().splitlines()] if a.backend_mode=='stereo_imu' else []
            for r in traces[::max(1,len(traces)//100)]:
                for title,values in [('bias',r['latest_bias']),('gravity',r['gravity_world']),('velocity',r['latest_velocity_world'])]:
                    for axis,v in enumerate(values):logger.report_scalar('IMU_'+title,str(axis),value=v,iteration=r['step'])
                logger.report_scalar('IMU_cost','chi2',value=r['imu_chi2'],iteration=r['step'])
            status='done';print('IMU_DONE',key,'wall_s',elapsed,'APE',metrics['ape_se3_rmse_m'],flush=True)
        except BaseException as exc:
            error=str(exc);(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
        finally:
            for f in sorted(out.iterdir()):
                if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
            task.flush(wait_for_uploads=True)
            needed={'setup.json','run_stats.json','metrics.json','traj_tum.txt'}
            if a.backend_mode=='stereo_imu':needed|={'imu_config.json','imu_state.npz','imu_iterations.jsonl'}
            if status=='done' and not needed<=set(Task.get_task(task_id=task.id).artifacts):status='failed';error='Required artifacts unverified'
            tid=task.id;task.close()
            if status=='failed':Task.get_task(task_id=tid).mark_failed(force=True,status_reason=(error or 'failed')[:150])
            ledger.append(dict(key=key,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_wall_s_cumulative=spent,error=error,runtime_revision=runtime_revision))
            ledger_path.write_text(json.dumps(ledger,indent=2))
            if inflight.exists():inflight.unlink()
        if status=='failed':raise SystemExit(1)
    print('IMU_BATCH_FINISHED',json.dumps(dict(child_wall_s=spent,safety_ceiling_s=budget,jobs=len(ledger))),flush=True)


if __name__=='__main__':main()
