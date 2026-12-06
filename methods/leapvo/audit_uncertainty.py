"""CPU check: does network uncertainty order fitted BA residuals?

Join only latest-prediction factors by global source/target and exact target
coordinates. Remove self observations and duplicate source/target pairs. This
is an in-sample residual diagnostic, not calibration against true image motion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr


def matched(s,z):
    queries=z['queries'][0];start=int(z['window_start']);S=z['coords_vars'].shape[1]
    times=queries[:,0].astype(int);unique,counts=np.unique(times,return_counts=True)
    if len(set(counts))!=1:raise ValueError('Nonuniform patch layout')
    M=int(counts[0]);ids=(start+times)*M+np.arange(len(times))%M
    order=np.argsort(ids);ii=np.searchsorted(ids[order],s['kk']);ok=ii<len(ids)
    ii=np.minimum(ii,len(ids)-1);q=order[ii];ok&=ids[q]==s['kk']
    tj=s['jj'].astype(int)-start;ok&=(tj>=0)&(tj<S)&(s['ii']!=s['jj'])
    tj=np.clip(tj,0,S-1)
    target=z['targets'][0].reshape(S,-1,2)[tj,q]
    ok&=np.max(np.abs(s['targets']-target),axis=1)<1e-4
    ok&=s['effective_weights'].sum(1)>0
    selected=np.flatnonzero(ok)
    pair=s['kk'][selected].astype(np.int64)*int(s['n_poses'])+s['jj'][selected]
    # Latest occurrence: duplicated factors must not inflate sample count.
    _,reverse=np.unique(pair[::-1],return_index=True);selected=selected[::-1][reverse]
    return dict(sigma=z['coords_vars'][0,tj[selected],q[selected]].astype(float),
                residual_rms=np.sqrt(np.mean(s['residual'][selected].astype(float)**2,axis=1)),
                effective_weight=np.mean(s['effective_weights'][selected],axis=1).astype(float),
                top20=queries[q[selected],2]<.2*int(z['image_shape'][0]))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dataset',required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from clearml import Task
    task=Task.init(project_name='vio-bench',task_name=f'leapvo/{a.dataset}/uncertainty_residual_cpu_20261105',
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.add_tags(['cpu-only','ba-diagnostic','HIG-115'])
    source=(a.run/'clearml_task_id.txt').read_text().strip()
    task.connect(dict(source_gpu_task=source,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      gpu_inference=False,scope='latest-prediction accepted non-self unique source-target factors'))
    (a.out/'clearml_task_id.txt').write_text(task.id)
    all_rows=[];windows=[]
    try:
        for f in sorted((a.run/'ba_audit').glob('*.npz')):
            track=a.run/'tracking_audit'/f.name
            if not track.exists():continue
            row=matched(np.load(f),np.load(track));n=len(row['sigma'])
            if n<10:raise ValueError(f'Insufficient joined observations: {f.name}, {n}')
            corr=float(spearmanr(row['sigma'],row['residual_rms']).statistic)
            windows.append(dict(frame=int(np.load(f)['frame']),joined_factors=n,spearman_sigma_residual=corr))
            all_rows.append(row)
        joined={k:np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]}
        bins=[]
        cuts=[0,.5,1,2,4,8,float('inf')]
        for lo,hi in zip(cuts,cuts[1:]):
            mask=(joined['sigma']>=lo)&(joined['sigma']<hi);n=int(mask.sum())
            bins.append(dict(lower_sigma=lo,upper_sigma=hi if np.isfinite(hi) else None,count=n,
                residual_rms_median=float(np.median(joined['residual_rms'][mask])) if n else None,
                residual_rms_p90=float(np.quantile(joined['residual_rms'][mask],.9)) if n else None,
                effective_weight_mean=float(joined['effective_weight'][mask].mean()) if n else None,
                sky_proxy_share=float(joined['top20'][mask].mean()) if n else None))
        result=dict(dataset=a.dataset,source_gpu_task=source,windows=len(windows),joined_factors=len(joined['sigma']),
            median_window_spearman=float(np.median([r['spearman_sigma_residual'] for r in windows])),
            pooled_spearman=float(spearmanr(joined['sigma'],joined['residual_rms']).statistic),bins=bins,per_window=windows,
            limitations='Accepted latest-prediction factors; fitted in-sample residual; correlated windows and observations; not GT calibration.',gpu_imported='torch' in sys.modules)
        assert not result['gpu_imported']
        (a.out/'uncertainty_summary.json').write_text(json.dumps(result,indent=2))
        for name in ('median_window_spearman','pooled_spearman','joined_factors'):task.get_logger().report_single_value(name,result[name])
        task.upload_artifact('uncertainty_summary.json',artifact_object=str(a.out/'uncertainty_summary.json'))
        task.upload_artifact('source.py',artifact_object=str(Path(__file__)))
        task.flush(wait_for_uploads=True)
        if 'uncertainty_summary.json' not in Task.get_task(task_id=task.id).artifacts:raise RuntimeError('Upload unverified')
        print(json.dumps({k:v for k,v in result.items() if k!='per_window'},indent=2),flush=True)
    except BaseException:
        task.mark_failed(status_reason='CPU uncertainty audit failed');raise
    finally:task.close()


if __name__=='__main__':main()
