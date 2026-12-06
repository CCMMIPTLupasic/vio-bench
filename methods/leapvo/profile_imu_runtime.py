"""CPU-only profile of the existing IMU implementation; logs each job ClearML."""
import argparse
import os
from pathlib import Path
import sys
import time
import json
import hashlib
import cProfile
import pstats
import io


def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,choices=(1,4),required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--code',type=Path,required=True);a=p.parse_args()
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]=str(a.threads)
    if hasattr(os,'sched_setaffinity'):
        cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cpus[4:8] if len(cpus)>=8 else cpus)
    from clearml import Task
    import numpy as np
    import yaml
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(a.code/'methods/leapvo'))
    from ba_audit import normal_system
    from joint_imu import JointIMU
    root=Path('/home/andreyostanin/vb/frontends-20261106');a.out.mkdir(parents=True,exist_ok=True)
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/cpu/imu_runtime_blas{a.threads}_20261106',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','IMU-runtime','review-draft','HIG-115']);(a.out/'task_id.txt').write_text(task.id)
    config=dict(threads=a.threads,affinity=sorted(os.sched_getaffinity(0)),code=str(a.code),GPU=False,
        source_sha256={n:hashlib.sha256((a.code/'methods/leapvo'/n).read_bytes()).hexdigest() for n in ('joint_imu.py','imu_preintegration.py')})
    task.connect(config)
    try:
        ds='rosario';prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/rosario/sequence03')
        s=dict(np.load(root/'runs-detba/rosario/full/cotracker_superpoint/ba_audit/window_000128.npz'))
        raw=np.loadtxt(prep/'mav0/imu0/data.csv',delimiter=',',comments='#')
        cfg=yaml.safe_load((root/'runs-imu-v1-r2/configs/rosario.yaml').read_text())
        Tcb=np.linalg.inv(np.asarray(yaml.safe_load((prep/'intrinsics.yaml').read_text())['T_imu_rect']))
        data=s['poses_cw'];T=np.tile(np.eye(4),(len(data),1,1));T[:,:3,3]=data[:,:3];T[:,:3,:3]=Rotation.from_quat(data[:,3:]).as_matrix()
        q=normal_system(s);engine=JointIMU.from_config(raw,Tcb,cfg)
        t=time.perf_counter();engine.solve(T,s['timestamps'],int(s['fixedp']),q['S'],q['y']);cold=time.perf_counter()-t
        timings=[];prof=cProfile.Profile();prof.enable()
        for _ in range(5):
            t=time.perf_counter();engine.solve(T,s['timestamps'],int(s['fixedp']),q['S'],q['y']);timings.append(time.perf_counter()-t)
        prof.disable();stream=io.StringIO();pstats.Stats(prof,stream=stream).sort_stats('cumtime').print_stats(35)
        (a.out/'profile.txt').write_text(stream.getvalue());result=dict(config=config,cold_s=cold,warm_step_s=timings,mean_warm_step_s=float(np.mean(timings)))
        (a.out/'metrics.json').write_text(json.dumps(result,indent=2));task.get_logger().report_single_value('mean_warm_step_s',result['mean_warm_step_s'])
        for path in a.out.iterdir():
            if path.is_file():task.upload_artifact(path.name,artifact_object=str(path))
        task.flush(wait_for_uploads=True);print(json.dumps(result),flush=True);print(stream.getvalue(),flush=True)
    except BaseException:
        task.mark_failed(force=True,status_reason='CPU profile failed');raise
    finally:task.close()


if __name__=='__main__':main()
