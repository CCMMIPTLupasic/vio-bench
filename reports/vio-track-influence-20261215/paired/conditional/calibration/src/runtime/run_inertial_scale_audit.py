"""Per-dataset/per-window ClearML CPU experiment for offline IMU scale alignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback
import zipfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['rosario','m3ed'],required=True)
    p.add_argument('--interval',type=float,choices=[1.,2.,4.],required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--prep',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--calibration-seconds',type=float,choices=[20.,40.],default=None)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only experiment')
    if hasattr(os,'sched_setaffinity'):
        cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cores[2:4] if len(cores)>4 else cores[:2])
    from clearml import Task
    suffix=f'_initial{a.calibration_seconds:g}s' if a.calibration_seconds else ''
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/offline_inertial_scale_tau{a.interval:g}{suffix}_cpu_20261106',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','offline-inertial-scale','HIG-115','review-draft'])
    (a.out/'clearml_task_id.txt').write_text(task.id);failure=None
    try:
        import numpy as np,yaml
        from scipy.spatial.transform import Rotation
        from inertial_scale import constraints,fit_scale
        from score_frontend import evaluate
        import inertial_scale,score_frontend,speed_eval,camera_shape_eval
        def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        imu_path=a.prep/'mav0/imu0/data.csv';I=yaml.safe_load((a.prep/'intrinsics.yaml').read_text())
        est=np.loadtxt(a.run/'traj_tum.txt');imu=np.loadtxt(imu_path,delimiter=',',comments='#')
        imu=imu[np.isfinite(imu).all(1)];imu=imu[np.r_[True,np.diff(imu[:,0])>0]]
        measured=np.column_stack([imu[:,0]/1e9,imu[:,4:7]])
        median_acc=float(np.median(np.linalg.norm(measured[:,1:],axis=1)))
        if not 7<median_acc<13:raise ValueError('IMU acceleration units/frame need audit: norm '+str(median_acc))
        params=dict(source_task=(a.run/'clearml_task_id.txt').read_text().strip(),interval_s=a.interval,split=.6,calibration_seconds=a.calibration_seconds,
            velocity_sigma_mps=.05,bias_sigma_mps2=.2,gravity_sigma_mps2=.02,gravity_mps2=9.80665,
            estimator='eliminate velocities, adjacent position preintegrals; fixed visual R, constant accel bias, Gaussian bias/gravity priors; Huber measurement residuals only, scipy least_squares',
            GT_used='evaluation only; no GT read before all scale fits finish',scale_bounds=[.1,10.],
            calibration_sha=sha(a.prep/'intrinsics.yaml'),IMU_sha=sha(imu_path),trajectory_sha=sha(a.run/'traj_tum.txt'),
            limits='CPU2 only, no neural inference, offline postprocess; cannot claim online VIO',median_acceleration_norm_mps2=median_acc)
        task.connect(params);(a.out/'setup.json').write_text(json.dumps(params,indent=2))
        rot=Rotation.from_quat(est[:,4:8]);tbc=np.asarray(I['T_imu_rect'])[:3,3]
        pc=est[:,1:4]+rot.apply(tbc);lever=-rot.apply(tbc)
        A,b,mid=constraints(est[:,0],pc,est[:,4:8],tbc,measured,a.interval)
        split=a.calibration_seconds or .6*(est[-1,0]-est[0,0]);fits={}
        folds=[('first',mid<split-a.interval)]
        if a.calibration_seconds is None:folds.append(('last',mid>split+a.interval))
        for fold,mask in folds:
            if mask.sum()<6:raise ValueError('Insufficient training constraints')
            fitted=fit_scale(A[mask],b[mask]);fitted['constraint_triplets']=int(mask.sum());fits[fold]=fitted
            print('INERTIAL_SCALE_FIT',a.dataset,a.interval,fold,json.dumps(fitted),flush=True)
        # Only evaluation below this point reads ground truth.
        results={}
        for fold,fit in fits.items():
            out=a.out/('fit-'+fold);out.mkdir(exist_ok=True)
            new=est.copy();new[:,1:4]=fit['scale']*pc+lever
            np.savetxt(out/'traj_tum.txt',new,fmt='%.9f')
            full=evaluate(a.prep,out,a.dataset)
            hold=out/'heldout';hold.mkdir(exist_ok=True)
            mask=(est[:,0]-est[0,0]>split+a.interval) if fold=='first' else (est[:,0]-est[0,0]<split-a.interval)
            np.savetxt(hold/'traj_tum.txt',new[mask],fmt='%.9f');held=evaluate(a.prep,hold,a.dataset)
            original=hold/'baseline';original.mkdir(exist_ok=True);np.savetxt(original/'traj_tum.txt',est[mask],fmt='%.9f')
            control=evaluate(a.prep,original,a.dataset)
            results[fold]=dict(fit=fit,full_metrics=full,heldout_metrics=held,heldout_control=control)
            for name,value in dict(scale=fit['scale'],excitation=fit['scale_excitation_fraction'],
                full_ape=full['ape_se3_rmse_m'],heldout_speed3=held['speed']['3s']['rel_med'],
                control_heldout_speed3=control['speed']['3s']['rel_med']).items():task.get_logger().report_single_value(fold+'/'+name,value)
        result=dict(dataset=a.dataset,interval_s=a.interval,calibration_seconds=a.calibration_seconds,folds=results,
            limitation='Offline scale-only fit using visual rotations, accelerometer with assumed constant bias and priors. Fit halves exclude boundary intervals; GT only evaluation. Unreliable if poor excitation, split instability or bound-hitting. Does not implement full VIO.',torch_imported='torch' in __import__('sys').modules)
        assert not result['torch_imported'];(a.out/'inertial_scale_audit.json').write_text(json.dumps(result,indent=2))
        with zipfile.ZipFile(a.out/'trajectories_and_metrics.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in a.out.glob('fit-*/**/*'):
                if f.is_file():z.write(f,str(f.relative_to(a.out)))
        with zipfile.ZipFile(a.out/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in [Path(__file__)]+[Path(m.__file__) for m in (inertial_scale,score_frontend,speed_eval,camera_shape_eval)]:z.write(f,f.name)
    except BaseException as error:failure=error;(a.out/'error.txt').write_text(traceback.format_exc())
    finally:
        for f in a.out.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);tid=task.id;task.close()
        if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:150])
    if failure:raise failure


if __name__=='__main__':main()
