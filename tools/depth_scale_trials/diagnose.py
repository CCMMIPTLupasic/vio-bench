"""Post-hoc diagnostics of the existing paired runs; no method inputs changed."""
import json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'results/depth-scale-trials-20261203'
OUT=D/'diagnosis-20261204'

def fit(x,y,scale=False):
    a=x-x.mean(0);b=y-y.mean(0);u,s,v=np.linalg.svd(a.T@b)
    det=np.linalg.det(u@v);R=u@np.diag([1,1,det])@v
    gain=float((s*np.array([1,1,det])).sum()/np.sum(a*a)) if scale else 1.
    aligned=gain*a@R+y.mean(0);error=np.linalg.norm(aligned-y,axis=1)
    return dict(rmse=float(np.sqrt(np.mean(error**2))),scale=gain),error,aligned

def chords(t,points,gt):
    # Endpoints are existing common-GT timestamps, never interpolated across
    # missing GPS. Disjoint nominal3s bins; save actual interval lengths.
    ix=np.unique(np.clip(np.searchsorted(t,np.arange(t[0],t[-1],3.)),0,len(t)-1))
    rows=[]
    for i,j in zip(ix[:-1],ix[1:]):
        g=float(np.linalg.norm(gt[j]-gt[i]));p=float(np.linalg.norm(points[j]-points[i]))
        if g>.5:rows.append(dict(start_s=float(t[i]-t[0]),end_s=float(t[j]-t[0]),duration_s=float(t[j]-t[i]),gt_m=g,estimated_m=p,ratio=p/g,GT_direction=((gt[j]-gt[i])/g).tolist()))
    return rows

def main():
    OUT.mkdir(exist_ok=True)
    setup=dict(kind='post-hoc analysis of completed immutable cached all/drop/late runs; no new odometry',evaluation='sameGT intersection; one globalSE3scale1 primary; globalSim3 is GT-fitted diagnostic only',windows='disjoint nominal3s, actual endpoints at commonGT times; movementGT>.5m',phases='six equal-duration bins chosen before reading results; no segment realignment',orientation='relative to all-depth after matching initial rotation; no orientationGT',limitations='last-depth snapshots do not contain the route history; no causal claim about individual gate thresholds from trajectories alone',GPU=False,source_runs='existing exp/*-depth-{all,drop,late}-full-20261203')
    (OUT/'setup.json').write_text(json.dumps(setup,indent=2))
    all_results={}
    for case in ('m3ed','rosario','park','garden','terrasentia'):
        arrays={};runs={};poses={}
        for mode in ('all','drop','late'):
            h=D/'gpu/jobs'/case/mode/'full';runs[mode]=json.loads((h/'result.json').read_text())
            folder=h/'gyro_online/heading'
            arrays[mode]=np.loadtxt(folder/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt'),ndmin=2)
            poses[mode]=np.loadtxt(folder/'traj_tum.txt',ndmin=2)
        common=None
        for a in arrays.values():
            k=np.rint(a[:,0]*1e6).astype('int64');common=k if common is None else np.intersect1d(common,k)
        selected={}
        for mode,a in arrays.items():
            k=np.rint(a[:,0]*1e6).astype('int64');j=np.searchsorted(k,common)
            assert np.array_equal(k[j],common);selected[mode]=a[j]
        t=selected['all'][:,0];gt=selected['all'][:,4:7];rel=t-t[0];duration=np.ptp(t)
        reference=Slerp(poses['all'][:,0],Rotation.from_quat(poses['all'][:,4:]))(t)
        result={};trace={'relative_common_GT_time_s':rel,'reference_xyz':gt}
        for mode,a in selected.items():
            assert np.allclose(a[:,4:7],gt,rtol=0,atol=1e-5)
            primary,error,aligned=fit(a[:,1:4],gt)
            diagnostic,_,_=fit(a[:,1:4],gt,True)
            windows=chords(t,a[:,1:4],gt)
            rot=Slerp(poses[mode][:,0],Rotation.from_quat(poses[mode][:,4:]))(t)
            correction=reference[0]*rot[0].inv()
            angles=np.rad2deg(((correction*rot).inv()*reference).magnitude())
            bins=[]
            for b in range(6):
                lo,hi=duration*b/6,duration*(b+1)/6
                mask=(rel>=lo)&((rel<=hi) if b==5 else (rel<hi))
                selected_windows=[w for w in windows if lo<=(w['start_s']+w['end_s'])/2<hi]
                g=sum(w['gt_m'] for w in selected_windows);p=sum(w['estimated_m'] for w in selected_windows)
                bins.append(dict(start_s=float(lo),end_s=float(hi),GT=int(mask.sum()),RMSE_global_SE3_m=float(np.sqrt(np.mean(error[mask]**2))),chord_sum_ratio=p/g if g else None,GT_chord_sum_m=g,estimated_chord_sum_m=p))
            memory=runs[mode]['memory']
            result[mode]=dict(GT=len(t),SE3_APE_m=primary['rmse'],diagnostic_Sim3_APE_m=diagnostic['rmse'],GT_fitted_global_scale=diagnostic['scale'],MSE_fraction_removed_by_global_scale=1-diagnostic['rmse']**2/primary['rmse']**2,peak_error_m=float(error.max()),peak_error_time_s=float(rel[error.argmax()]),sum_3s_GT_chords_m=sum(w['gt_m'] for w in windows),sum_3s_estimated_chords_m=sum(w['estimated_m'] for w in windows),median_chord_ratio=float(np.median([w['ratio'] for w in windows])),orientation_difference_from_all_median_deg=float(np.median(angles)),orientation_difference_from_all_p95_deg=float(np.percentile(angles,95)),phases=bins,chords=windows,resources=dict(cached_wall_s=runs[mode]['wall_total_s'],recording_s=runs[mode]['duration_s'],allocated_MiB=memory['peak_allocated_mib'],reserved_MiB=memory['peak_reserved_mib'],device_MiB=runs[mode]['sampled_device_peak_MiB'],CPU_peak_RSS_MiB=runs[mode]['CPU_child_peak_RSS_MiB'],p50_s=runs[mode]['frame_p50_s'],p95_s=runs[mode]['frame_p95_s'],input_frames=runs[mode]['processed_frames'],emitted_poses=runs[mode]['gyro_summary']['emitted_frames']))
            trace[mode+'_error_m']=error;trace[mode+'_aligned_xyz']=aligned
        all_results[case]=result
        np.savez_compressed(OUT/(case+'-trace.npz'),timestamp_s=t,**trace)
    resets={}
    for mode in ('drop','late'):
        w=all_results['terrasentia'][mode]['chords'];events=[]
        for i in range(1,len(w)):
            if w[i]['ratio']-w[i-1]['ratio']<=.4:continue
            if w[i]['start_s']-w[i-1]['end_s']>4:continue
            before=np.array(w[max(0,i-2)]['GT_direction']);after=np.array(w[min(len(w)-1,i+1)]['GT_direction'])
            events.append(dict(time_since_first_common_GT_s=w[i]['start_s'],ratio_before=w[i-1]['ratio'],ratio_after=w[i]['ratio'],GPS_travel_direction_change_deg=float(np.rad2deg(np.arccos(np.clip(before@after,-1,1))))))
        resets[mode]=events
    (OUT/'reset-pattern.json').write_text(json.dumps(dict(kind='exploratory post-hoc pattern, threshold chosen after viewing plots; not causal factor evidence',rule='ratio increase>.4 in adjacent nominal3s windows; gap<=4s; compare GPS travel directions across neighbor windows',events=resets),indent=2))
    (OUT/'diagnosis.json').write_text(json.dumps(all_results,indent=2))
    for c,r in all_results.items():
        print(c,{k:dict(APE=round(v['SE3_APE_m'],3),Sim3=round(v['diagnostic_Sim3_APE_m'],3),scale=round(v['GT_fitted_global_scale'],3),chord_ratio=round(v['sum_3s_estimated_chords_m']/v['sum_3s_GT_chords_m'],3),rotation_p95=round(v['orientation_difference_from_all_p95_deg'],3)) for k,v in r.items()})

if __name__=='__main__':main()
