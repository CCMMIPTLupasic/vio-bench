"""Check that positive projection constraints preserve the scale-bias result."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from run import OUT,PACKET,COUNTS,TRACKS
from window_proxy import build,optimize


def run():
    start=time.perf_counter();variants=json.loads((OUT/'amendment5.json').read_text())['variants'];p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');c=np.load(OUT/'candidate-tracks.npz');rows=[]
    for count in COUNTS:
        key=f'w{count}_'
        for variant in variants:
            image='_image_' in variant or '_refined_' in variant;prior='source' if '_source_' in variant else 'both';C,rho,d,meta=build(p,g,c,count,'image' if image else 'all',prior,'corrected')
            if '_refined_' in variant:
                born=p[key+'query'][:,0].astype(int);base=p[key+'visible'].copy()
                for track in TRACKS:base&=c[key+track+'_valid']&np.isfinite(c[key+track]).all(2)
                base&=(np.arange(12)[:,None]>born[None,:])&p[key+'valid_query'][None,:]
                points=np.flatnonzero(base.sum(0)>=2);dst,pid=np.where(base[:,points]);np.testing.assert_array_equal(dst,d['dst']);np.testing.assert_array_equal(pid,d['pid']);d['observed'][:,:2]=c[key+'ct3_refined'][dst,points[pid]]
            src,dst,pid=d['src'],d['dst'],d['pid'];relative=np.einsum('nji,njk->nik',d['R'][dst],d['R'][src]);a=np.einsum('nij,nj->ni',relative,d['rays'][pid]);X=a/rho[pid,None]+np.einsum('nji,nj->ni',d['R'][dst],C[src]-C[dst]);good=X[:,2]>.05
            for name in ('src','dst','pid','observed','target_weight'):d[name]=d[name][good]
            d['strict_cheirality']=True;est,rr,info=optimize(C,rho,d);assert info['behind_fraction']==0
            truth=C-C[0];delta=est-est[0];den=float(np.sum(truth**2));scale=float(np.sum(delta*truth)/den) if den>.01 else None
            rows.append(dict(window=count,variant=variant,metric_gain=scale,initial_rejected_edges=int(np.sum(~good)),**info))
    result=dict(status='done',rows=rows,CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'positive-check.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':run()
