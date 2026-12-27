"""CPU shadow test of the selector on saved native-LEAP BA linearizations.

No new tracking. A local counterfactual is not a filtered trajectory result.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation,Slerp
from ba_audit import replay
from information_selector import point_schur_blocks,choose_tracks
from analyze_ba_snapshots import rigid_align,retract,body_points


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['rosario','m3ed'],required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--prep',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source-frontend',default='native LEAP',choices=['native LEAP','CoTracker3 + SuperPoint'])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only check requires CUDA disabled')
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/information_selection_shadow_cpu_20261106',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','shadow-selection','not-end-to-end','HIG-115']);(a.out/'clearml_task_id.txt').write_text(task.id)
    task.connect({'source_task':(a.run/'clearml_task_id.txt').read_text().strip(),'seed':'frame id','point_cap_per_source':50,'maxlogdet_candidate_sample':8,'translation_unit_m':1.,'rotation_unit_rad':.1,'window_sample':'saved final '+a.source_frontend+' linearizations','GPU_inference':False})
    error=None
    try:
        if hasattr(os,'sched_setaffinity'):
            cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cores[-2:])
        I=yaml.safe_load((a.prep/'intrinsics.yaml').read_text());Tcb=np.linalg.inv(I['T_imu_rect'])
        arm=np.asarray(yaml.safe_load((a.prep/'lever.yaml').read_text())['prism']['position_in_imu']) if (a.prep/'lever.yaml').exists() else np.zeros(3)
        gt=np.loadtxt(a.prep/'gt_tum.txt');est=np.loadtxt(a.run/'traj_tum.txt')
        pg=gt[(gt[:,0]>=est[0,0])&(gt[:,0]<=est[-1,0])];pe=est[:,1:4]+Rotation.from_quat(est[:,4:8]).apply(arm)
        pi=np.column_stack([np.interp(pg[:,0],est[:,0],pe[:,i]) for i in range(3)]);Ra,ta=rigid_align(pi,pg[:,1:4])
        def score(s,dx):
            poses=retract(s['poses_cw'],dx,int(s['fixedp']));pos,_=body_points(poses,Tcb,arm)
            ts=s['timestamps'];mask=(ts>=gt[0,0])&(ts<=gt[-1,0]);mask[:int(s['fixedp'])]=False
            g=np.column_stack([np.interp(ts[mask],gt[:,0],gt[:,i]) for i in (1,2,3)])
            return float(np.sqrt(np.mean(np.sum((pos[mask]@Ra.T+ta-g)**2,axis=1))))
        records=[]
        for f in sorted((a.run/'ba_audit').glob('*.npz')):
            s=np.load(f);base=replay(s)
            if not np.allclose(base['delta_pose'],s['delta_pose_gpu'],rtol=.005,atol=1e-5):raise ValueError('Original CPU/GPU step mismatch')
            ids=s['point_ids'];h=point_schur_blocks(s['ii'],s['jj'],s['kk'],ids,s['Ji'],s['Jj'],s['Jz'],s['effective_weights'],int(s['n_poses']),int(s['fixedp']),s['depth_prior_weight'],s['lmbda'])
            baseline=score(s,base['delta_pose']);row={'frame':int(s['frame']),'base_position_rmse_m':baseline,'cases':{}}
            def point_stats(keep):
                selected=np.isin(ids,keep);edge=np.isin(s['kk'],keep)&(s['effective_weights'].sum(1)>0)
                pixels=np.asarray(s['point_uvrho'])[selected,:2]
                groups=ids[selected]//100
                cells=np.column_stack([groups,(pixels[:,0]/I['width']*6).astype(int),(pixels[:,1]/I['height']*4).astype(int)])
                rho=np.asarray(s['point_uvrho'])[selected,2];dw=np.asarray(s['depth_prior_weight'])[selected]
                valid=dw>0;disp=np.asarray(s['depth_prior'])[selected]*I['fx']*I['baseline_m']
                return dict(points=int(selected.sum()),active_edges=int(edge.sum()),
                    median_stereo_disparity_px=float(np.median(disp[valid])) if valid.any() else None,
                    stereo_fraction=float(valid.mean()) if selected.any() else None,
                    median_optimized_stereo_disagreement_px=float(np.median(abs(rho[valid]*I['fx']*I['baseline_m']-disp[valid]))) if valid.any() else None,
                    median_residual_px=float(np.median(np.linalg.norm(np.asarray(s['residual'])[edge],axis=1))) if edge.any() else None,
                    spatial_cells_per_source=float(len(np.unique(cells,axis=0))/max(1,len(np.unique(groups)))))
            row['all_point_statistics']=point_stats(ids)
            counts=[]
            for mode in ('random','information'):
                keep,info=choose_tracks(h,ids,per_frame=50,mode=mode,seed=int(s['frame']))
                counts.append(len(keep));solution=replay(s,ids[~np.isin(ids,keep)])
                row['cases'][mode]=dict(**info,position_rmse_delta_m=score(s,solution['delta_pose'])-baseline,
                    translation_update_change=float(np.linalg.norm((solution['delta_pose']-base['delta_pose'])[:,:3])),
                    rotation_update_change_rad=float(np.linalg.norm((solution['delta_pose']-base['delta_pose'])[:,3:])),
                    retained_point_ids=keep.tolist(),point_statistics=point_stats(keep))
            assert counts[0]==counts[1]
            records.append(row)
            if len(records)%8==0:print('SHADOW_CPU',a.dataset,len(records),flush=True)
        summary={mode:{'median_position_delta_m':float(np.median([r['cases'][mode]['position_rmse_delta_m'] for r in records])),
                       'improved_fraction':float(np.mean([r['cases'][mode]['position_rmse_delta_m']<0 for r in records])),
                       'median_logdet':float(np.median([r['cases'][mode]['logdet'] for r in records]))} for mode in ('random','information')}
        summary['information_better_than_random_fraction']=float(np.mean([r['cases']['information']['position_rmse_delta_m']<r['cases']['random']['position_rmse_delta_m'] for r in records]))
        result={'dataset':a.dataset,'source_frontend':a.source_frontend,'windows':len(records),'summary':summary,'records':records,'limitation':a.source_frontend+' saved-state frozen local test; no new tracking or end-to-end filtering; descriptive residuals use the source BA and do not independently identify outliers; correlated windows, n=1','torch_imported':'torch' in sys.modules}
        assert not result['torch_imported'];(a.out/'shadow_selection.json').write_text(json.dumps(result,indent=2))
        for mode in ('random','information'):
            for k,v in summary[mode].items():task.get_logger().report_single_value(mode+'/'+k,v)
        print(json.dumps(summary),flush=True)
    except BaseException as e:
        import traceback
        error=e;(a.out/'error.txt').write_text(traceback.format_exc())
    finally:
        for f in a.out.iterdir():
            if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
        for f in (Path(__file__),Path(__file__).with_name('information_selector.py')):task.upload_artifact('source_'+f.name,artifact_object=str(f))
        task.flush(wait_for_uploads=True);tid=task.id;task.close()
        if error:Task.get_task(task_id=tid).mark_failed(status_reason=str(error)[:180],force=True)
    if error:raise error


if __name__=='__main__':main()
