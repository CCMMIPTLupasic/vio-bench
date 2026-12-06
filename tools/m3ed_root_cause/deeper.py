"""Independent image reference, matched selection controls and code-path audit."""
import ast,hashlib,json,time
from pathlib import Path
import numpy as np
from run import ROOT,OUT,PACKET,COUNTS,TRACKS,solve,triangulate,stats


def gauge(rows):
    if not rows:return None
    x=np.array([r['reference_rho'] for r in rows]);y=np.array([r['observed_rho'] for r in rows]);w=np.array([min(r['precision'],1e6) for r in rows]);a=1.
    for _ in range(30):
        norm=np.abs(a*x-y)*np.sqrt(w);robust=np.minimum(1,3/np.maximum(norm,1e-12));ww=w*robust
        newer=float(np.sum(ww*x*y)/np.sum(ww*x*x))
        if abs(newer-a)<1e-10:a=newer;break
        a=newer
    return dict(observations=len(rows),points=len(set(r['point'] for r in rows)),metric_scale=1/a,
                normalized_residual_at_GT=stats((x-y)*np.sqrt(w)),normalized_residual_at_fit=stats((a*x-y)*np.sqrt(w)))


def reference_probe(p,g,c):
    K=p['K'];reference_rows=[];gains=[];counts=[];point_rows=[]
    for count in COUNTS:
        key=f'w{count}_';q=p[key+'query'];born=q[:,0].astype(int);valid=p[key+'valid_query'];R=g[key+'Rwc'];C=g[key+'position'];common=p[key+'visible'].copy()
        for track in TRACKS:common&=c[key+track+'_valid']&np.isfinite(c[key+track]).all(2)
        all_count=0;paired_count=0
        for i in np.flatnonzero(valid):
            s=born[i];select=np.flatnonzero(common[:,i]&(np.arange(12)>=s))
            if len(select)<4 or np.linalg.norm(np.ptp(C[select],axis=0))<=.1:continue
            refs={};ok=True
            for name in TRACKS:
                xy=c[key+name][select,i];world=triangulate(xy,select,K,R,C)
                if world is None:ok=False;break
                cam=np.einsum('nji,nj->ni',R[select],world-C[select]);Z=cam[:,2]
                if (Z<=.3).any() or (Z>=100).any():ok=False;break
                uv=cam[:,:2]/Z[:,None]*np.diag(K)[:2]+K[:2,2];res=np.linalg.norm(uv-xy,axis=1)
                rays=world-C[select];rays/=np.linalg.norm(rays,axis=1)[:,None];parallax=np.degrees(np.arccos(np.clip((rays@rays.T).min(),-1,1)))
                if parallax<1 or np.median(res)>2 or np.quantile(res,.9)>4:ok=False;break
                source_Z=float((R[s].T@(world-C[s]))[2])
                if not .3<source_Z<100:ok=False;break
                refs[name]=dict(source_Z=source_Z,target_Z=Z)
            if not ok:continue
            all_count+=1;has_source=p[key+'source_precision'][i]>0 and p[key+'source_rho'][i]>0
            target_ids=[k for k,j in enumerate(select) if j>s and p[key+'target_precision'][j,i]>0 and p[key+'target_rho'][j,i]>0]
            paired=has_source and bool(target_ids);paired_count+=int(paired)
            for name in TRACKS:
                ref=refs[name];point_rows.append(dict(window=count,point=int(i),tracker=name,source_reference_Z=ref['source_Z'],has_source=bool(has_source),paired=bool(paired),
                    native_source_Z=1/float(p[key+'source_rho'][i]) if has_source else None,
                    CT3_reference_over_LK=refs['ct3']['source_Z']/refs['lk_proxy']['source_Z']))
                if has_source:reference_rows.append(dict(window=count,point=int(i),tracker=name,kind='source',paired=bool(paired),reference_rho=1/ref['source_Z'],
                    observed_rho=float(p[key+'source_rho'][i]),precision=float(p[key+'source_precision'][i])))
                for k in target_ids:
                    j=select[k];reference_rows.append(dict(window=count,point=int(i),tracker=name,kind='target',paired=bool(paired),reference_rho=1/ref['target_Z'][k],
                        observed_rho=float(p[key+'target_rho'][j,i]),precision=float(p[key+'target_precision'][j,i])))
        counts.append(dict(window=count,identical_quality_points=all_count,paired_source_target_points=paired_count))
        for name in TRACKS:
            for kind in ('source','target','both'):
                for scope in ('all','paired'):
                    rows=[r for r in reference_rows if r['window']==count and r['tracker']==name and (kind=='both' or r['kind']==kind) and (scope=='all' or r['paired'])]
                    gains.append(dict(window=count,tracker=name,kind=kind,support=scope,gauge=gauge(rows)))
    return dict(counts=counts,gains=gains,observations=reference_rows,points=point_rows)


def random_probe(p,g,c):
    original=json.loads((OUT/'translation-pairs.json').read_text());pairs=[r for r in original if r['variant']=='ct3_corrected_GT' and r['GT_distance_m']>=.1];K=p['K'];fb=float(p['fb']);out=[]
    for row in pairs:
        count=row['window'];s=row['birth'];j=row['target'];key=f'w{count}_';q=p[key+'query'];born=q[:,0].astype(int);rho=p[key+'source_rho'];prec=p[key+'source_precision'];xy=p[key+'tracks']
        ids=np.flatnonzero(p[key+'valid_query']&(born==s)&p[key+'visible'][j]&(prec>0)&(rho>1.5/fb)&np.isfinite(xy[j]).all(1))
        kept=ids.copy()
        for t in TRACKS:kept=kept[c[key+t+'_valid'][j,kept]&np.isfinite(c[key+t][j,kept]).all(1)]
        R=g[key+'Rwc'];C=g[key+'position'];relativeR=R[j].T@R[s];truth=R[j].T@(C[s]-C[j]);den=truth@truth
        def score(selected):
            t,fit=solve(q[selected,1:],xy[j,selected],rho[selected],relativeR,K)
            return float(t@truth/den)
        kept_ratio=score(kept);assert abs(kept_ratio-row['along_GT_ratio'])<1e-8
        edges=np.quantile(rho[ids],[0,.25,.5,.75,1]);depth_bin=np.searchsorted(edges[1:-1],rho,'right');quad=(q[:,1]>=K[0,2]).astype(int)+2*(q[:,2]>=K[1,2]).astype(int);strata=4*depth_bin+quad
        groups=[(ids[strata[ids]==b],int(np.sum(strata[kept]==b))) for b in np.unique(strata[kept])]
        draws={'uniform':[],'depth_spatial':[]}
        for seed in range(100):
            rng=np.random.default_rng(seed+100000*count+1000*s+10*j)
            draws['uniform'].append(score(rng.choice(ids,len(kept),replace=False)))
            sample=np.concatenate([rng.choice(pool,n,replace=False) for pool,n in groups]);assert len(sample)==len(kept)
            draws['depth_spatial'].append(score(sample))
        out.append(dict(window=count,birth=s,target=j,all_points=len(ids),kept_points=len(kept),all_ratio=score(ids),kept_ratio=kept_ratio,
            selected_abs_error=abs(kept_ratio-1),uniform=stats(draws['uniform']),depth_spatial=stats(draws['depth_spatial']),
            uniform_fraction_error_le_kept=float(np.mean(np.abs(np.array(draws['uniform'])-1)<=abs(kept_ratio-1))),
            matched_fraction_error_le_kept=float(np.mean(np.abs(np.array(draws['depth_spatial'])-1)<=abs(kept_ratio-1))),draws=draws))
    return out


def code_probe():
    file=ROOT/'results/m3ed-sparse-stereo-20261205/runtime/jobs/m3ed/native_r1/temporal_depth_birth_only.py'
    tree=ast.parse(file.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrackedDepth');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='rows')
    stmt=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='active' for t in n.targets));expr=ast.Expression(body=stmt.value)
    evals=[]
    for weight in (1.,1e-3,1e-8,0.):
        active=eval(compile(expr,str(file),'eval'),{'cpu':lambda x:x,'visual_weights':np.full((1,3,2,1),weight)})
        evals.append(dict(visual_weight=weight,active=active.tolist()))
    return dict(source=str(file.relative_to(ROOT)),SHA256=hashlib.sha256(file.read_bytes()).hexdigest(),line=stmt.lineno,
                exact_executed_active_expression=ast.unparse(stmt.value),checks=evals,
                visual_weight_read_lines=[n.lineno for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id=='visual_weights' and isinstance(n.ctx,ast.Load)],
                scope='Exact activation predicate executed with NumPy inputs. No torch BA execution; downstream source uses depth precision and its own residual Huber, not visual-weight magnitude.')


def run():
    start=time.perf_counter();assert (OUT/'amendment2.json').exists();p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');c=np.load(OUT/'candidate-tracks.npz')
    references=reference_probe(p,g,c);(OUT/'independent-reference.json').write_text(json.dumps(references,indent=2));print('Image reference done',references['counts'],flush=True)
    code=code_probe();(OUT/'code-confidence-audit.json').write_text(json.dumps(code,indent=2));print('Source confidence predicate verified',flush=True)
    random=random_probe(p,g,c);(OUT/'random-controls.json').write_text(json.dumps(random,indent=2));print('Random controls done',len(random),'pairs',flush=True)
    summary=dict(status='done',CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'deeper-result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__':run()
