"""One cached causal job, independent process, ClearML and resource accounting."""
import fcntl,json,os,resource,signal,subprocess,sys,tarfile,threading,time,traceback
from pathlib import Path
import numpy as np
from clearml import Task
H=Path(__file__).resolve().parent
key,variant,mode=sys.argv[1:4];full=mode=='full';job=H/'jobs'/key/variant
grant=json.loads((H/'grant.json').read_text());deadline=grant['deadline_unix']-grant['GPU_reserve_s']
out=job/mode;out.mkdir(exist_ok=True)
(out/'job-source.py').write_bytes(Path(__file__).read_bytes())
setup=json.loads((job/'setup.json').read_text());p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']==key)
cmd=setup['command'];cmd[cmd.index('--out')+1]=str(out)
if not full:cmd+=['--stop-after-seconds','12']
task=Task.init(project_name='vio-bench',task_name=f'm3ed-sparse-stereo/{key}/{variant}/{mode}/20261205',task_type=Task.TaskTypes.testing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
task.add_tags(['m3ed-sparse-stereo','cached-SPCT3','fresh-NN-depth' if variant.startswith('mono_') else 'recorded-depth','as-emitted','accel-OFF','review-draft'])
admission=json.loads((H/'resource-admission.json').read_text()) if (H/'resource-admission.json').exists() else dict(allow_foreign=False)
task.connect(dict(setup=setup,command=cmd,resource_admission=admission,limits='2700s/job; operator2h deadline in grant.json; reserve600s; serialourGPU,no paidresources',authorization=grant['authorization'],evaluation='sameGT across current cached controls; one globalSE3scale1; TerraGPSXY with assumedz0',driver_environment=json.loads((H/'driver-env.json').read_text())))
(out/'task.json').write_text(json.dumps(dict(id=task.id)));(out/'command.json').write_text(json.dumps(cmd,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_LAUNCH_BLOCKING='0',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONPATH=':'.join([str(job),str(H),str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]))
stop=threading.Event();device=[];own_memory=[];foreign={};child_pid=[None]
def sample():
    while not stop.is_set():
        try:device.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).splitlines()[0]))
        except Exception:pass
        try:
            output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
            for line in output.splitlines():
                pid,memory=line.split(',');pid=int(pid);memory=float(memory)
                if pid==child_pid[0]:own_memory.append(memory)
                else:foreign[pid]=max(foreign.get(pid,0),memory)
        except Exception:pass
        stop.wait(.25)
t=threading.Thread(target=sample,daemon=True)
gpu_lock=None
try:
    if env.get('VIO_JOB_MANAGES_LOCK')=='1':
        gpu_lock=(Path.home()/'vb/.gpu-estimator.lock').open('a')
        until=deadline
        while True:
            if time.time()>until:raise TimeoutError('Research deadline waiting for GPU')
            try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(1)
        while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            if admission.get('allow_foreign'):
                free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if free>=admission['min_free_MiB']:break
            if time.time()>until:raise TimeoutError('Research deadline waiting for idle GPU')
            time.sleep(2)
    assert admission.get('allow_foreign') or not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
    t.start();start=time.perf_counter()
    with (out/'process.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(H/'child_guard.py')]+cmd,cwd=p['code_root'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        child_pid[0]=process.pid
        remaining=max(1,min(2700,deadline-time.time()))
        try:rc=process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait();raise
    wall=time.perf_counter()-start
    stop.set();t.join(4)
    if gpu_lock is not None:fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close();gpu_lock=None
    if rc:raise RuntimeError('Cached entry exit '+str(rc))
    stats=json.loads((out/'run_stats.json').read_text());assert stats['frontend']['tracker_calls']==0
    assert stats['frontend']['cache_reads']>0
    events=[json.loads(s) for s in (out/'online/events.jsonl').read_text().splitlines()]
    assert all(e['max_camera_frame_used']==e['frame'] and e['IMU_samples_read']==0 for e in events)
    if full:assert len(events)==c['frames']
    sys.path[:0]=[str(H),p['code_root'],str(Path(p['code_root'])/'methods/leapvo')]
    from replay_emitted import evaluate_case
    depth_file=out/'track_depth_summary.json'
    depth_stats=json.loads(depth_file.read_text()) if depth_file.exists() else dict(policy='birth_only',target_depth_factors_used=False)
    result=dict(status='done',case=key,variant=variant,mode=mode,task_id=task.id,processed_frames=len(events),wall_total_s=wall,duration_s=events[-1]['timestamp_s']-events[0]['timestamp_s'],frame_p50_s=float(np.median([e['frame_compute_s'] for e in events[40:]])),frame_p95_s=float(np.percentile([e['frame_compute_s'] for e in events[40:]],95)),memory=json.loads((out/'stage_memory.json').read_text()),sampled_device_peak_MiB=max(device) if device else None,CPU_child_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,depth_statistics=depth_stats,scope=setup['timing'],methods={},own_process_GPU_peak_MiB=max(own_memory) if own_memory else None,foreign_compute_pids_seen=foreign,GPU_compute_contention=bool(foreign))
    result['ratio']=wall/result['duration_s']
    from evaluate_live import finish_gyro
    finish_gyro(p,c,out,result,full)
    if full and variant.startswith('live_'):
        from score_frontend import evaluate
        folder=out/'gyro_online/heading_scaled'
        m=evaluate(Path(c['prepared']),folder,c['dataset'])
        m.update(common_gt_ape_se3_m=m['ape_se3_rmse_m'],common_gt_used=m['n_gt_matched'],common_gt_total=result['methods']['heading']['common_gt_total'])
        assert m['common_gt_used']==result['methods']['heading']['common_gt_used']
        result['methods']['heading_scaled']=m
        measured=[json.loads(s)['frame_compute_s'] for s in (out/'gyro_online/events.jsonl').read_text().splitlines()]
        result['frame_p50_s']=float(np.median(measured[40:]));result['frame_p95_s']=float(np.percentile(measured[40:],95))
        result['frame_timing_scope']='cached BA plus fresh sparse stereo; post-initialization gyro events, first40 excluded'
    if full:
        result['methods']['visual']=result['gyro_gated_visual']
        result['visual_metric_scope']='gyro-gated support shared with heading; native visual stream retained separately'
    if full and key=='terrasentia':
        from tools.terrasentia.score_ape import score
        gps=np.loadtxt(Path(c['prepared'])/'reference/gps.csv',delimiter=',',ndmin=2)
        for method in ('visual','heading','full_gyro'):
            folder=out/'gyro_online'/method
            _,a=score(gps,np.loadtxt(folder/'traj_tum.txt',ndmin=2),[.06,-.01,-.37],assume_planar_reference=True)
            np.savetxt(folder/'matched_position_eval.txt',np.c_[a['t'],a['raw_estimated_antenna_xyz'],a['reference_assumed_xyz']])
    result['gyro_execution_mode']='live past-only gyro sidecar during cached BA pass; no BA feedback'
    result['geometry_order']=setup['geometry_order']
    if (out/'factorial-summary.json').exists():result['factorial']=json.loads((out/'factorial-summary.json').read_text())
    result['sparse_stereo']=json.loads((out/'sparse-stereo-summary.json').read_text())
    (out/'result.json').write_text(json.dumps(result,indent=2))
    # Scalar API is quota-blocked; exact scalars stay in per-job result.json artifact.

except BaseException:
    (out/'error.txt').write_text(traceback.format_exc());raise
finally:
    stop.set()
    if t.is_alive():t.join(4)
    if gpu_lock is not None:fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close()
    sources=[job/'entry.py',job/'setup.json',job/'temporal_depth_birth_only.py',H/'depth_policies.py',H/'child_guard.py',Path(__file__)]
    if variant.startswith('live_'):sources += [job/'gyro_observer.py',H/'live_scale.py',H/'stereo_core.py']
    if variant.startswith('mono_'):sources += [H/'birth_completion.py',H/'depth-models/unidepth-vits/config.json',H/'unidepth-src/unidepth/utils/visualization.py']
    sources += [f for f in (job/'geometry_provider.py',job/'factorial.py',H/'CPU-contracts.txt') if f.exists()]
    sources += [job/n for n in ('adapter.py','sparse_stereo.py','stereo_matcher.py')]
    bundle=job/(mode+'-clearml-bundle.tar.gz')
    assert not bundle.exists(),'Preserve unexpected prior bundle'
    with tarfile.open(bundle,'w:gz') as tar:
        for f in out.rglob('*'):
            if f.is_file() and not f.is_symlink():tar.add(f,arcname=str(f.relative_to(out)),recursive=False)
        for f in sources:tar.add(f,arcname='source/'+f.name,recursive=False)
    task.upload_artifact('run-bundle',artifact_object=str(bundle),wait_on_upload=True)
    if (out/'result.json').exists():task.upload_artifact('metrics',artifact_object=str(out/'result.json'),wait_on_upload=True)
    task.upload_artifact('setup',artifact_object=str(job/'setup.json'),wait_on_upload=True)
    bundle.unlink()  # only this disposable upload archive; original run files retained
    if (out/'result.json').exists():task.mark_completed()
    else:task.mark_failed(status_reason='Cached depth ablation failed; see error/log')
    task.close()
