"""Fresh visual stream with passive live gyro-heading/fullgyro sidecar; accelOFF."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from clearml import Task
from make_visual import make

H=Path(__file__).resolve().parent;key=sys.argv[1];full='--full' in sys.argv
p=json.loads((H/'plan.json').read_text());c=next(x for x in p['cases'] if x['key']==key)
out=H/(key+('-full' if full else '-smoke'));out.mkdir(exist_ok=True)
casefile=H/(key+'-observer.json');casefile.write_text(json.dumps(c))
entry=H/(key+'-entry.py');source=make(Path(p['code_root'])/'methods/leapvo/leap_stereo.py',entry,casefile)
parent=Path(c['visual_parent']);cmd=json.loads((parent/'command.json').read_text());cmd[:3]=[sys.executable,'-u',str(entry)];cmd[cmd.index('--out')+1]=str(out)
if not full:cmd+=['--max-frames','80']
cmd=[sys.executable,'-u',str(H/'blocking_entry.py'),'0',str(H/'leapvo-controlled.py'),str(entry)]+cmd[3:]
assert cmd[cmd.index('--mode')+1]=='rgbd'
assert not any(x in cmd for x in ('--imu-config','--graph-imu-config','--rotation-imu-config','--track-gyro-config'))
task=Task.init(project_name='vio-bench',task_name=f'lk-tracker-suite/ct3/{key}/'+('full' if full else 'smoke')+'/755d154/20261128',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
task.add_tags(['visual-plus-gyro-heading','gyro-sidecar-live','accel-OFF','as-emitted','GPU-authorized','review-draft'])
task.connect(dict(case=c,command=cmd,source=source,sensors='pure visual BA plus in-loop past-only gyro-heading/fullgyro sidecar; accelOFF; no gyro feedback to BA',geometry='upstream755d154 auto manifest; M3ED+1.5px, Rosario published rays, others raw',calibration_note='M3ED offset author calibrated from LiDAR on same route; no runtime LiDAR or GT',evaluation='globalSE3scale1; native visual initialization, no4s gyro omission',limits='2700s/job;original matrix24h stage, unchanged deadline;existingGPU serial,no paidresources',vram_variant=p['vram_variant'],timing_caveat='serial paired n1; measured end-to-end, no concurrent own GPU job',authorization='30Nov explicit user all remaining nonScout datasets LK tracker; matched CT3 controls for same drop-missing-birth;existingGPU,no paidresources,3hstage45minjob'))
(out/'task.json').write_text(json.dumps(dict(id=task.id)));(out/'command.json').write_text(json.dumps(cmd,indent=2))
env=dict(os.environ,CUDA_LAUNCH_BLOCKING='0',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps')+':'+str(H)+':'+str(Path(p['code_root'])/'methods/leapvo')+':'+p['code_root'])
import threading
stop_sample=threading.Event();device_peaks=[]
def sample_device():
    while not stop_sample.is_set():
        try:device_peaks.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3).splitlines()[0]))
        except Exception:pass
        stop_sample.wait(.25)
sampler=threading.Thread(target=sample_device,daemon=True);sampler.start()
started=time.perf_counter()
try:
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
    with (out/'process.log').open('w') as log:subprocess.run(cmd,env=env,cwd=p['code_root'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2700 if full else 600)
    wall=time.perf_counter()-started
    events=[json.loads(x) for x in (out/'online/events.jsonl').read_text().splitlines()]
    expected=c['frames'] if full else 80
    assert len(events)==expected and all(e['max_camera_frame_used']==e['frame'] and e['IMU_samples_read']==0 and e['max_imu_time_used_s'] is None for e in events)
    stats=json.loads((out/'run_stats.json').read_text())
    assert all(stats.get(k) is None for k in ('rotation_imu','graph_imu','track_gyro'))
    identity=stats['depth_uncertainty']
    if key in ('m3ed','rosario'):assert 'depth_geometry' in identity
    summary=json.loads((out/'online/online-summary.json').read_text());memory=json.loads((out/'stage_memory.json').read_text())
    duration=events[-1]['timestamp_s']-events[0]['timestamp_s'];costs=[e['frame_compute_s'] for e in events[40:]]
    result=dict(status='done',vram_variant=p['vram_variant'],runtime_scope='fresh full visual inference; concurrent CPU LK preparation may affect wall',pure_visual=True,gyro_heading_live=True,wall_total_s=wall,duration_s=duration,ratio=wall/duration,summary=summary,memory=memory,depth_geometry=identity.get('depth_geometry','raw'),frame_median_after_startup_s=float(np.median(costs)),frame_p95_after_startup_s=float(np.percentile(costs,95)),task_id=task.id)
    if full:
        sys.path[:0]=[p['code_root'],str(Path(p['code_root'])/'methods/leapvo')]
        if key=='terrasentia':from tools.tracked_depth_bench.terra_evaluation import evaluate
        else:from score_frontend import evaluate
        folder=out/'online/visual';m=evaluate(Path(c['prepared']),folder,c['dataset'])
        if key=='park':
            from scipy.spatial.transform import Rotation,Slerp
            import yaml
            d=np.loadtxt(folder/'traj_tum.txt');gt=np.loadtxt(H/'common-gt.txt');gt=gt[np.argsort(gt[:,0],kind='stable')];gt=gt[np.r_[True,np.diff(gt[:,0])>0]]
            gt=gt[(gt[:,0]>=d[0,0])&(gt[:,0]<=d[-1,0])];arm=np.array(yaml.safe_load((Path(c['prepared'])/'lever.yaml').read_text())['prism']['position_in_imu'])
            points=np.column_stack([np.interp(gt[:,0],d[:,0],d[:,i]) for i in (1,2,3)])+Slerp(d[:,0],Rotation.from_quat(d[:,4:]))(gt[:,0]).apply(arm)
            u,_,vt=np.linalg.svd((points-points.mean(0)).T@(gt[:,1:4]-gt[:,1:4].mean(0)));A=u@np.diag([1,1,np.sign(np.linalg.det(u@vt))])@vt;aligned=(points-points.mean(0))@A+gt[:,1:4].mean(0)
            m.update(common_gt_ape_se3_m=float(np.sqrt(np.mean(np.sum((aligned-gt[:,1:4])**2,axis=1)))),common_gt_used=len(gt))
            np.savetxt(folder/'common_gt_aligned.txt',np.c_[gt[:,0],aligned,gt[:,1:4],np.linalg.norm(aligned-gt[:,1:4],axis=1)])
        else:m.update(common_gt_ape_se3_m=m['ape_se3_rmse_m'],common_gt_used=m.get('n_gt_matched',len(m.get('matched_GPS',[]))))
        result['methods']=dict(visual=m)
        task.get_logger().report_single_value('visual_APE_SE3_m',m['common_gt_ape_se3_m'])
    result['sampled_device_peak_MiB']=max(device_peaks) if device_peaks else None
    import resource
    result['CPU_child_peak_RSS_MiB']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024
    result['tracker_statistics']=stats['frontend']
    result['depth_statistics']=json.loads((out/'track_depth_summary.json').read_text())
    assert result['depth_statistics']['accepted_without_birth_depth']==0
    result['tracker_profile']='ct3'
    gyro_summary=json.loads((out/'gyro_online/online-summary.json').read_text())
    gyro_events=[json.loads(x) for x in (out/'gyro_online/events.jsonl').read_text().splitlines()]
    assert all(e['max_imu_time_used_s']<=e['timestamp_s']+1e-9 and e['max_camera_frame_used']==e['frame'] for e in gyro_events)
    assert not gyro_summary['accelerometer_used'] and gyro_summary['causal']
    result['gyro_summary']=gyro_summary
    result['gyro_execution']='live inside current-frame processing; passive sidecar,no gyro feedback to visualBA'
    if full:
        import replay_emitted
        gyro_clock=time.perf_counter()
        # Same evaluator, different output folder. Preserve native-start visual metric separately.
        replay_emitted.H=H
        original=out/'online';gyro_out=out/'gyro-evaluation';gyro_out.mkdir(exist_ok=True)
        if not (gyro_out/'online').exists():(gyro_out/'online').symlink_to(out/'gyro_online',target_is_directory=True)
        gyro_metrics=replay_emitted.evaluate_case(p,c,gyro_out)
        result['gyro_methods']=gyro_metrics
        result['methods']['heading']=gyro_metrics['heading'];result['methods']['full_gyro']=gyro_metrics['full_gyro']
        result['gyro_evaluation_CPU_s']=time.perf_counter()-gyro_clock
        for method in ('heading','full_gyro'):task.get_logger().report_single_value(method+'_APE_SE3_m',gyro_metrics[method]['common_gt_ape_se3_m'])
    from evaluate_live import finish_gyro
    finish_gyro(p,c,out,result,full)
    if full and key=='terrasentia':
        from tools.terrasentia.score_ape import score
        gps=np.loadtxt(Path(c['prepared'])/'reference/gps.csv',delimiter=',',ndmin=2)
        for prefix,method in [('online','visual'),('gyro_online','heading')]:
            folder=out/prefix/method
            _,arrays=score(gps,np.loadtxt(folder/'traj_tum.txt',ndmin=2),[.06,-.01,-.37],assume_planar_reference=True)
            np.savetxt(folder/'matched_position_eval.txt',np.c_[arrays['t'],arrays['raw_estimated_antenna_xyz'],arrays['reference_assumed_xyz']])
    (out/'result.json').write_text(json.dumps(result,indent=2))
    for k in ('wall_total_s','duration_s','ratio'):task.get_logger().report_single_value(k,result[k])
except BaseException:
    (out/'error.txt').write_text(traceback.format_exc());raise
finally:
    stop_sample.set();sampler.join(timeout=4)
    for f in out.rglob('*'):
        if f.is_file() and f.suffix in ('.json','.jsonl','.log','.txt'):task.upload_artifact(str(f.relative_to(out)),artifact_object=str(f),wait_on_upload=True)
    for f in H.glob('*.py'):task.upload_artifact('source-'+f.name,artifact_object=str(f),wait_on_upload=True)
    if (out/'result.json').exists():task.mark_completed()
    else:task.mark_failed(status_reason='See pure visual error/log')
    task.close()
