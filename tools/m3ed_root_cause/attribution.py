"""Support and conflicting metric-scale evidence; no frontend rerun."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from run import ROOT,OUT,PACKET,COUNTS,TRACKS,geometry,solve,stats


def run():
    start=time.perf_counter();assert (OUT/'amendment1.json').exists()
    p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');tracks=np.load(OUT/'candidate-tracks.npz');K=p['K'];fb=float(p['fb'])
    geoms=[];allpairs=[];scale_pairs=[];support=[]
    original=json.loads((OUT/'translation-pairs.json').read_text())
    for count in COUNTS:
        key=f'w{count}_';q=p[key+'query'];born=q[:,0].astype(int);valid=p[key+'valid_query'];vis=p[key+'visible'];xy=p[key+'tracks'];rho=p[key+'source_rho'];prec=p[key+'source_precision']
        R=g[key+'Rwc'];C=g[key+'position'];gyro=p[key+'rotations'];tt=p[key+'timestamps'];common=vis.copy()
        for name in TRACKS:common&=tracks[key+name+'_valid']&np.isfinite(tracks[key+name]).all(2)
        for name in TRACKS:geoms.append(dict(window=count,tracker=name,support='identical3way',**geometry(q,tracks[key+name],common,valid,K,R,C)))
        for s in range(6):
            for gap in (1,3,6):
                j=s+gap
                if j>=12:continue
                ids=np.flatnonzero(valid&(born==s)&vis[j]&(prec>0)&(rho>1.5/fb)&np.isfinite(xy[j]).all(1))
                selected=ids[common[j,ids]]
                support.append(dict(window=count,birth=s,target=j,all_CT3_depth=len(ids),shared3way_depth=len(selected)))
                if len(ids)<10:continue
                truth=R[j].T@(C[s]-C[j]);distance=float(np.linalg.norm(truth))
                for depth in ('corrected','raw'):
                    rr=rho[ids]-(1.5/fb if depth=='raw' else 0)
                    for rotation,Rs in [('GT',R),('gyro',gyro)]:
                        est,fit=solve(q[ids,1:],xy[j,ids],rr,Rs[j].T@Rs[s],K)
                        allpairs.append(dict(window=count,birth=s,target=j,variant=f'ct3_all_{depth}_{rotation}',points=len(ids),GT_distance_m=distance,
                            along_GT_ratio=float(est@truth/distance**2) if distance>=.1 else None,
                            length_ratio=float(np.linalg.norm(est)/distance) if distance>=.1 else None,
                            direction_deg=float(np.degrees(np.arccos(np.clip(est@truth/(np.linalg.norm(est)*distance),-1,1)))) if distance>=.1 and np.linalg.norm(est)>1e-8 else None,
                            **fit))
                targetrho=p[key+'target_rho'][j];targetprec=p[key+'target_precision'][j]
                both=ids[(targetrho[ids]>1.5/fb)&(targetprec[ids]>0)]
                if len(both)<10:continue
                rays=np.c_[(q[both,1:]-K[:2,2])/np.diag(K)[:2],np.ones(len(both))];relativeR=R[j].T@R[s]
                for depth in ('corrected','raw'):
                    delta=1.5/fb if depth=='raw' else 0;rs=rho[both]-delta;rt=targetrho[both]-delta
                    X=(rays/rs[:,None])@relativeR.T
                    def coords(scale):return X+float(scale[0])*truth
                    def projected(scale):
                        Y=coords(scale);z=Y[:,2];z=np.maximum(z,.05)
                        return Y[:,:2]/z[:,None]*np.diag(K)[:2]+K[:2,2]
                    def res2D(scale):return (projected(scale)-xy[j,both]).ravel()
                    def resZ(scale):return (1/np.maximum(coords(scale)[:,2],.05)-rt)/(.5/fb)
                    fit2=least_squares(res2D,[1.],bounds=([.2],[2.]),loss='huber',f_scale=2,max_nfev=60)
                    fitz=least_squares(resZ,[1.],bounds=([.2],[2.]),loss='huber',f_scale=3,max_nfev=60)
                    scale_pairs.append(dict(window=count,birth=s,target=j,depth=depth,points=len(both),GT_distance_m=distance,
                        scale_2D=float(fit2.x[0]),scale_target_depth=float(fitz.x[0]),at_bound_2D=bool(abs(fit2.x[0]-.2)<1e-4 or abs(fit2.x[0]-2)<1e-4),
                        at_bound_depth=bool(abs(fitz.x[0]-.2)<1e-4 or abs(fitz.x[0]-2)<1e-4),success_2D=bool(fit2.success),success_depth=bool(fitz.success),
                        target_normalized_residual_at_GT=stats(resZ([1.])),pixel_residual_at_GT=stats(np.linalg.norm(res2D([1.]).reshape(-1,2),axis=1))))
    (OUT/'paired-geometry.json').write_text(json.dumps(geoms,indent=2));(OUT/'all-CT3-translation.json').write_text(json.dumps(allpairs,indent=2))
    (OUT/'scale-evidence-pairs.json').write_text(json.dumps(scale_pairs,indent=2));(OUT/'support.json').write_text(json.dumps(support,indent=2))
    summaries=[]
    for variant in json.loads((OUT/'amendment1.json').read_text())['variants'][:4]:
        rows=[r for r in allpairs if r['variant']==variant and r['along_GT_ratio'] is not None]
        commonkeys={(r['window'],r['birth'],r['target']) for r in original if r['variant']=='ct3_corrected_GT'}
        paired=[r for r in rows if (r['window'],r['birth'],r['target']) in commonkeys]
        summaries.append(dict(variant=variant,moving_pairs=len(rows),along_GT_ratio=stats([r['along_GT_ratio'] for r in rows]),
            same_pair_count=len(paired),along_GT_ratio_on_original_pairs=stats([r['along_GT_ratio'] for r in paired]),failures=sum(not r['success'] for r in rows)))
    scales=[]
    for depth in ('corrected','raw'):
        rows=[r for r in scale_pairs if r['depth']==depth and r['GT_distance_m']>=.1]
        scales.append(dict(depth=depth,moving_pairs=len(rows),scale_2D=stats([r['scale_2D'] for r in rows]),scale_target_depth=stats([r['scale_target_depth'] for r in rows]),
            depth_scale_below_2D=sum(r['scale_target_depth']<r['scale_2D'] for r in rows),bound_2D=sum(r['at_bound_2D'] for r in rows),bound_depth=sum(r['at_bound_depth'] for r in rows)))
    result=dict(status='done',all_CT3=summaries,scale_evidence=scales,CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'attribution.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':run()
