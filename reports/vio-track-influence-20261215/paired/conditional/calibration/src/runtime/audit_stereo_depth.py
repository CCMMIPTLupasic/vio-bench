"""CPU-only inspection of saved CoTracker/SP BA depths against stereo reliability."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prep',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only diagnostic')
    if hasattr(os,'sched_setaffinity'):
        cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cores[4:6] if len(cores)>8 else cores[-2:])
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/stereo_prior_reliability_cpu_20261106',
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','depth-scale-diagnostic','HIG-115']);a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'clearml_task_id.txt').write_text(task.id)
    task.connect(dict(source_task=(a.run/'clearml_task_id.txt').read_text().strip(),LR_tolerance_px=1.,
                      near_disparity_px=4.,GPU=False,GT_depth=False,scope='internal agreement, not absolute depth accuracy'))
    error=None
    try:
        import cv2,numpy as np,yaml
        from depth_policy import stereo_matcher,left_right_gate
        cv2.setNumThreads(1);I=yaml.safe_load((a.prep/'intrinsics.yaml').read_text());fB=I['fx']*I['baseline_m']
        ndisp=int(np.clip(np.ceil(fB/.3/16)*16,64,128));lm=stereo_matcher(cv2,ndisp);rm=stereo_matcher(cv2,ndisp,True)
        rows=[x.split(',')[1] for x in (a.prep/'mav0/cam0/data.csv').read_text().splitlines() if x and not x.startswith('#')]
        frames={};records=[];delta=[];prior=[];lr=[];near=[];errors=[]
        for path in sorted((a.run/'ba_audit').glob('*.npz')):
            s=np.load(path);ids=s['point_ids'];weights=s['effective_weights'].sum(1)
            visual=np.bincount(np.searchsorted(ids,s['kk']),weights=weights>0,minlength=len(ids))>0
            active=(s['depth_prior_weight']>0)&visual;indices=np.flatnonzero(active)
            for k in indices:
                frame=int(ids[k]//100)
                if frame not in frames:
                    l=cv2.imread(str(a.prep/'mav0/cam0/data'/rows[frame]),0);r=cv2.imread(str(a.prep/'mav0/cam1/data'/rows[frame]),0)
                    dl=lm.compute(l,r).astype(np.float32)/16;dr=rm.compute(r,l).astype(np.float32)/16
                    gate,e=left_right_gate(dl,dr,ndisp);frames[frame]=(dl,gate,e)
                dl,gate,e=frames[frame];x,y=np.rint(s['point_uvrho'][k,:2]).astype(int)
                measured=float(s['depth_prior'][k]*fB);recomputed=float(dl[y,x])
                if abs(measured-recomputed)>.005:raise ValueError(f'Cannot reproduce source stereo prior: {measured} != {recomputed}')
                prior.append(measured);delta.append(float(s['point_uvrho'][k,2]*fB-measured));lr.append(bool(gate[y,x]));near.append(measured>=4);errors.append(float(e[y,x]))
            records.append(dict(frame=int(s['frame']),active_depth_priors=len(indices)))
            print('DEPTH_AUDIT',a.dataset,int(s['frame']),len(frames),flush=True)
        prior=np.asarray(prior);delta=np.asarray(delta);lr=np.asarray(lr);near=np.asarray(near)
        bins=[]
        for lo,hi in ((2,4),(4,8),(8,16),(16,129)):
            m=(prior>=lo)&(prior<hi)
            if m.any():bins.append(dict(disparity_interval_px=[lo,hi],n=int(m.sum()),LR_pass_fraction=float(lr[m].mean()),
                optimized_minus_stereo_px_median=float(np.median(delta[m])),median_abs_change_px=float(np.median(abs(delta[m])))))
        result=dict(dataset=a.dataset,source_task=(a.run/'clearml_task_id.txt').read_text().strip(),windows=len(records),
            active_point_samples=len(prior),source_frames_checked=len(frames),LR_pass_fraction=float(lr.mean()),
            disp4_pass_fraction=float(near.mean()),LR_bad_depth_change_median_px=float(np.median(delta[~lr])) if (~lr).any() else None,
            LR_good_depth_change_median_px=float(np.median(delta[lr])) if lr.any() else None,bins=bins,records=records,
            limitation='Repeated point samples across windows; internal BA/stereo agreement is not GT depth accuracy',torch_imported='torch' in sys.modules)
        assert not result['torch_imported'];(a.out/'stereo_depth_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        for k in ('windows','active_point_samples','LR_pass_fraction','disp4_pass_fraction'):task.get_logger().report_single_value(k,result[k])
    except BaseException as e:error=e;(a.out/'error.txt').write_text(traceback.format_exc())
    finally:
        for f in list(a.out.iterdir())+[Path(__file__),Path(__file__).with_name('depth_policy.py')]:
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);tid=task.id;task.close()
        if error:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(error)[:150])
    if error:raise error


if __name__=='__main__':main()
