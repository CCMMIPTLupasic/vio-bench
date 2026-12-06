"""Controlled coordinate/confidence interventions in the same CPU cost proxy."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from run import OUT,PACKET,COUNTS,TRACKS
from window_proxy import build,optimize


def run():
    start=time.perf_counter();variants=json.loads((OUT/'amendment4.json').read_text())['variants'];p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');c=np.load(OUT/'candidate-tracks.npz');rows=[];arrays={}
    for count in COUNTS:
        key=f'w{count}_'
        for variant in variants:
            refined='refined' in variant;prior='source' if '_source_' in variant else 'both';C,rho,d,meta=build(p,g,c,count,'image' if refined else 'all',prior,'corrected')
            mask=p[key+'visible'].copy()
            for name in TRACKS:mask&=c[key+name+'_valid']&np.isfinite(c[key+name]).all(2)
            # Reconstruct the frozen graph's exact landmark/edge order.
            born=p[key+'query'][:,0].astype(int);valid=p[key+'valid_query'];base=p[key+'visible'].copy()
            if refined:base&=mask
            base&=(np.arange(12)[:,None]>born[None,:])&valid[None,:]&np.isfinite(p[key+'tracks']).all(2)
            points=np.flatnonzero(base.sum(0)>=2);dst,pid=np.where(base[:,points]);np.testing.assert_array_equal(dst,d['dst']);np.testing.assert_array_equal(pid,d['pid'])
            if refined:d['observed'][:,:2]=c[key+'ct3_refined'][dst,points[pid]]
            else:
                quality=np.where(mask[dst,points[pid]],1.,.1);d['visual_reliability']=quality
                if '_joint_' in variant:d['target_reliability']=quality.copy()
            estimate,rr,info=optimize(C,rho,d);delta=estimate-estimate[0];truth=C-C[0];den=float(np.sum(truth**2));scale=float(np.sum(delta*truth)/den) if den>.01 else None
            rows.append(dict(window=count,variant=variant,metric_gain=scale,position_RMSE_m=float(np.sqrt(np.mean(np.sum((delta-truth)**2,axis=1)))),**meta,**info));arrays[f'w{count}_{variant}_C']=estimate
        print('windowinterventions',count,'done',flush=True)
    np.savez_compressed(OUT/'window-intervention-states.npz',**arrays)
    result=dict(status='done',rows=rows,CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        proxy_SHA256=hashlib.sha256(Path(__file__).with_name('window_proxy.py').read_bytes()).hexdigest(),scope='SameCPUproxy,original2D/depthfrozenexceptdeclaredintervention. Not actualestimator/online.')
    (OUT/'window-interventions.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':run()
