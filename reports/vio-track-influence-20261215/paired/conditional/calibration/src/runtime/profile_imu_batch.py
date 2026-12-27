"""CPU-only real-window parity/timing gate for exact batched IMU preintegration."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
from pathlib import Path
import sys
import json
import time
import hashlib


def main():
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from clearml import Task
    import numpy as np
    import yaml
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(a.code/'methods/leapvo'))
    from ba_audit import normal_system
    from joint_imu import JointIMU
    root=Path('/home/andreyostanin/vb/frontends-20261106');a.out.mkdir(parents=True,exist_ok=True)
    task=Task.init(project_name='vio-bench',task_name='leapvo/cpu/sphere_batched_preintegration_20261106',reuse_last_task_id=False,
        auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','HIG-115','exact-batch-parity','gravity-sphere','review-draft']);(a.out/'task_id.txt').write_text(task.id)
    config=dict(code=str(a.code),GPU=False,BLAS=1,repeats=12,data='M3ED saved window128; fixed S/y, no GT fit',
        source_sha256={n:hashlib.sha256((a.code/'methods/leapvo'/n).read_bytes()).hexdigest() for n in ('joint_imu.py','imu_preintegration.py')})
    task.connect(config)
    try:
        prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/m3ed/tree_tunnel')
        s=dict(np.load(root/'runs-detba/m3ed/full/cotracker_superpoint/ba_audit/window_000128.npz'));q=normal_system(s)
        raw=np.loadtxt(prep/'mav0/imu0/data.csv',delimiter=',',comments='#')
        cfg=yaml.safe_load((root/'runs-imu-v1-r4/configs/m3ed.yaml').read_text());cfg['gravity_constraint']='sphere'
        Tcb=np.linalg.inv(np.array(yaml.safe_load((prep/'intrinsics.yaml').read_text())['T_imu_rect']))
        data=s['poses_cw'];T=np.tile(np.eye(4),(len(data),1,1));T[:,:3,3]=data[:,:3];T[:,:3,:3]=Rotation.from_quat(data[:,3:]).as_matrix()
        engines={};timings={};outputs={}
        for backend in ('scalar','batched'):
            c=dict(cfg,preintegration_backend=backend);engines[backend]=JointIMU.from_config(raw,Tcb,c);timings[backend]=[]
            engines[backend].solve(T,s['timestamps'],int(s['fixedp']),q['S'],q['y'])
        max_difference=0.
        for _ in range(12):
            for backend in ('scalar','batched'):
                start=time.perf_counter();outputs[backend]=engines[backend].solve(T,s['timestamps'],int(s['fixedp']),q['S'],q['y'])
                timings[backend].append(time.perf_counter()-start)
                assert abs(np.linalg.norm(engines[backend].gravity)-cfg['gravity_magnitude'])<1e-10
            max_difference=max(max_difference,float(np.max(np.abs(outputs['scalar']-outputs['batched']))))
        assert max_difference<1e-7,max_difference
        med={k:float(np.median(v)) for k,v in timings.items()};result=dict(config=config,timings_s=timings,median_s=med,
            speedup=med['scalar']/med['batched'],max_pose_step_difference=max_difference,gravity_norm=cfg['gravity_magnitude'])
        (a.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        for k,v in med.items():task.get_logger().report_single_value(k+'_median_s',v)
        task.get_logger().report_single_value('speedup',result['speedup']);task.get_logger().report_single_value('max_pose_step_difference',max_difference)
        for f in a.out.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);print(json.dumps(result,indent=2),flush=True)
    except BaseException:
        task.mark_failed(force=True,status_reason='CPU batch parity/profile failed');raise
    finally:task.close()


if __name__=='__main__':main()
