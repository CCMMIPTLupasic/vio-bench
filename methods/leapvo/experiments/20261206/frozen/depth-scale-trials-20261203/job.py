"""One cached causal job, independent process, ClearML and resource accounting."""
import json,os,resource,signal,subprocess,sys,threading,time,traceback
from pathlib import Path
import numpy as np
from clearml import Task
H=Path(__file__).resolve().parent
key,variant,mode=sys.argv[1:4];full=mode=='full';job=H/'jobs'/key/variant
out=job/mode;out.mkdir(exist_ok=True)
setup=json.loads((job/'setup.json').read_text());p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']==key)
cmd=setup['command'];cmd[cmd.index('--out')+1]=str(out)
if not full:cmd+=['--stop-after-seconds','12']
task=Task.init(project_name='vio-bench',task_name=f'depth-scale-trials/{key}/{variant}/{mode}/20261203',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
task.add_tags(['depth-scale','cached-no-NN','as-emitted','accel-OFF','review-draft'])
task.connect(dict(setup=setup,command=cmd,limits='2700s/job,3hstage including queue,serial existingGPU,no paidresources',authorization='03Dec user asks to try proposed depth/scale methods',evaluation='sameGT across current cached controls; one globalSE3scale1; TerraGPSXY with assumedz0'))
(out/'task.json').write_text(json.dumps(dict(id=task.id)));(out/'command.json').write_text(json.dumps(cmd,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_LAUNCH_BLOCKING='0',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONPATH=':'.join([str(job),str(H),str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]))
stop=threading.Event();device=[]
def sample():
    while not stop.is_set():
        try:device.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).splitlines()[0]))
        except Exception:pass
        stop.wait(.25)
t=threading.Thread(target=sample,daemon=True)
try:
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
    t.start();start=time.perf_counter()
    with (out/'process.log').open('w') as log:
        process=subprocess.Popen(cmd,cwd=p['code_root'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=process.wait(timeout=2700)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait();raise
    wall=time.perf_counter()-start
    if rc:raise RuntimeError('Cached entry exit '+str(rc))
    stats=json.loads((out/'run_stats.json').read_text());assert stats['frontend']['tracker_calls']==0
    assert stats['frontend']['cache_reads']>0
    events=[json.loads(s) for s in (out/'online/events.jsonl').read_text().splitlines()]
    assert all(e['max_camera_frame_used']==e['frame'] and e['IMU_samples_read']==0 for e in events)
    if full:assert len(events)==c['frames']
    sys.path[:0]=[str(H),p['code_root'],str(Path(p['code_root'])/'methods/leapvo')]
    from replay_emitted import evaluate_case
    result=dict(status='done',case=key,variant=variant,mode=mode,task_id=task.id,processed_frames=len(events),wall_total_s=wall,duration_s=events[-1]['timestamp_s']-events[0]['timestamp_s'],frame_p50_s=float(np.median([e['frame_compute_s'] for e in events[40:]])),frame_p95_s=float(np.percentile([e['frame_compute_s'] for e in events[40:]],95)),memory=json.loads((out/'stage_memory.json').read_text()),sampled_device_peak_MiB=max(device) if device else None,CPU_child_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,depth_statistics=json.loads((out/'track_depth_summary.json').read_text()),scope=setup['timing'],methods={})
    result['ratio']=wall/result['duration_s']
    from evaluate_live import finish_gyro
    finish_gyro(p,c,out,result,full)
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
    (out/'result.json').write_text(json.dumps(result,indent=2))
    for name in ('wall_total_s','duration_s','ratio','processed_frames'):task.get_logger().report_single_value(name,result[name])
    for name,metrics in result['methods'].items():task.get_logger().report_single_value(name+'_APE_SE3_m',metrics['common_gt_ape_se3_m'])
except BaseException:
    (out/'error.txt').write_text(traceback.format_exc());raise
finally:
    stop.set()
    if t.is_alive():t.join(4)
    for f in out.rglob('*'):
        if f.is_file() and f.suffix in ('.json','.jsonl','.txt','.log'):task.upload_artifact(str(f.relative_to(out)),artifact_object=str(f),wait_on_upload=True)
    for f in [job/'entry.py',job/'setup.json',job/'temporal_depth_birth_only.py',H/'late_depth.py',Path(__file__)]:task.upload_artifact('source-'+f.name,artifact_object=str(f),wait_on_upload=True)
    if (out/'result.json').exists():task.mark_completed()
    else:task.mark_failed(status_reason='Cached depth ablation failed; see error/log')
    task.close()
