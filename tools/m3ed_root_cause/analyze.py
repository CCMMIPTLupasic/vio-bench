"""Rebuild the diagnostic conclusion from actual observations and controls."""
import csv,hashlib,json,time
from pathlib import Path
import numpy as np
from run import ROOT,OUT,PACKET,COUNTS,TRACKS,skew,stats


def load(name):return json.loads((OUT/name).read_text())


def selection_evidence(p,g,c):
    K=p['K'];inv=np.linalg.inv(K);rows=[]
    for count in COUNTS:
        key=f'w{count}_';q=p[key+'query'];xy=p[key+'tracks'];v=p[key+'visible'];valid=p[key+'valid_query'];R=g[key+'Rwc'];C=g[key+'position'];birth=q[:,0].astype(int)
        pools={(subset,group):[] for subset in ('all','source_depth') for group in ('kept','rejected')}
        for i in np.flatnonzero(valid):
            s=birth[i]
            for j in np.flatnonzero(v[:,i]&(np.arange(12)>s)):
                t=R[j].T@(C[s]-C[j])
                if np.linalg.norm(t)<.1:continue
                F=inv.T@skew(t)@(R[j].T@R[s])@inv;line=F@np.r_[q[i,1:],1.];den=np.linalg.norm(line[:2])
                if den<1e-12:continue
                distance=float(abs(line@np.r_[xy[j,i],1.])/den)
                group='kept' if c[key+'lk_proxy_valid'][j,i] and c[key+'ct3_refined_valid'][j,i] else 'rejected'
                pools['all',group].append(distance)
                if p[key+'source_precision'][i]>0:pools['source_depth',group].append(distance)
        for (subset,group),values in pools.items():rows.append(dict(window=count,subset=subset,group=group,epipolar_px=stats(values),over2px_fraction=float(np.mean(np.array(values)>2)) if values else None))
    return rows


def build():
    p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');c=np.load(OUT/'candidate-tracks.npz');fb=float(p['fb'])
    initial=load('result.json');attribution=load('attribution.json');random=load('random-controls.json');ref=load('independent-reference.json')
    window=load('window-proxy.json');extra=load('window-interventions.json');selection=selection_evidence(p,g,c)
    (OUT/'selection-evidence.json').write_text(json.dumps(selection,indent=2));controls=[]
    kept_error=float(np.mean([r['selected_abs_error'] for r in random]))
    for kind in ('uniform','depth_spatial'):
        byseed=np.mean([np.abs(np.array(r['draws'][kind])-1) for r in random],axis=0)
        controls.append(dict(strategy=kind,mean_absolute_scale_error=float(np.mean(byseed)),replicate_mean_error=stats(byseed),
            selected_mean_error=kept_error,fraction_replicates_error_le_selected=float(np.mean(byseed<=kept_error)),replicates=100,
            scope='Same11pairs,randomsubsetsnotindependenttrajectories; empiricalfraction,NOT a pvalue'))
    bias=[]
    for tracker in TRACKS:
        for kind in ('source','target'):
            rows=[r for r in ref['observations'] if r['tracker']==tracker and r['kind']==kind];groups={}
            for r in rows:groups.setdefault((r['window'],r['point']),[]).append((r['observed_rho']-r['reference_rho'])*fb)
            values=np.array([np.median(v) for v in groups.values()])
            bias.append(dict(tracker=tracker,kind=kind,observations=len(rows),points=len(values),point_disparity_bias_px=stats(values),
                positive_fraction=float(np.mean(values>0)),over_3sigma_fraction=float(np.mean(np.abs(values)>1.5))))
    proxy=[]
    for variant in sorted({r['variant'] for r in window['rows']+extra['rows']}):
        rows=[r for r in window['rows']+extra['rows'] if r['variant']==variant and r['metric_gain'] is not None]
        proxy.append(dict(variant=variant,windows=len(rows),metric_gain=stats([r['metric_gain'] for r in rows]),
            cost_ratio=stats([r['cost_final']/r['cost_initial'] for r in rows]),max_behind_fraction=max(r['behind_fraction'] for r in rows)))
    gauge=[]
    for tracker in TRACKS:
        for kind in ('source','target','both'):
            rows=[r for r in ref['gains'] if r['tracker']==tracker and r['kind']==kind and r['support']=='paired' and r['gauge']]
            gauge.append(dict(tracker=tracker,kind=kind,scale=stats([r['gauge']['metric_scale'] for r in rows])))
    native_pose=[r for r in attribution['all_CT3'] if r['variant']=='ct3_all_corrected_GT'][0]
    source_coverage=[dict(window=count,queries=int(p[f'w{count}_valid_query'].sum()),source_depth_points=int((p[f'w{count}_source_precision']>0).sum()),
                          timestamps=p[f'w{count}_timestamps'].tolist()) for count in COUNTS]
    earlier=ROOT/'results/m3ed-sparse-stereo-20261205/scale-diagnostic.json';full=json.loads(earlier.read_text())['replays']
    positive=load('positive-check.json');stability=[]
    for variant in sorted({r['variant'] for r in positive['rows']}):
        rows=[r for r in positive['rows'] if r['variant']==variant and r['metric_gain'] is not None]
        stability.append(dict(variant=variant,metric_gain=stats([r['metric_gain'] for r in rows]),initial_removed_edges=sum(r['initial_rejected_edges'] for r in rows),max_behind_fraction=max(r['behind_fraction'] for r in rows)))
    result=dict(status='done',updated_unix=time.time(),registered_diagnostics=sum(len(load(name)['variants']) for name in ('setup.json','amendment1.json','amendment2.json','amendment3.json','amendment4.json','amendment5.json')),
        windows=len(COUNTS),moving_windows=sum(x['identical_quality_points']>0 for x in ref['counts']),
        common_motion_pairs=initial['translation'][0]['moving_pairs'],all_CT3_motion=native_pose,
        common_motion=initial['translation'],selection_evidence=selection,random_controls=controls,bias=bias,proxy=proxy,gauge=gauge,
        reference_counts=ref['counts'],source_coverage=source_coverage,code_confidence=load('code-confidence-audit.json'),positive_projection_stability=stability,
        math_validation=load('math-validation.json'),Jacobian_check=window['Jacobian_check'],
        full_route_context=dict(raw_APE_m=full['raw']['APE_m'],diagnostic_Sim3_APE_m=full['raw']['Sim3_diagnostic_m'],
            first_fixed_APE_m=full['first_proposal']['APE_m'],first_fixed_gain=full['first_proposal']['frozen_gain'],GT=full['raw']['GT']),
        limitations=['SameM3EDroute,n1; selected8windows,stationarywindowunobservable.',
            'ImageLK uses lossy8.33Hzvideo,not original25HzLK or rawPNG. GPUhost unreachable directlyandviaBBA.',
            'GT+imageLKtriangulation is independentofCT3targetcoordinates butnot independentLiDARtruth; dependsGTcamera calibration.',
            'Diagnosticvalidity masks are exportedCT3visibility>.5,not completeoriginalBAacceptededgehistory.',
            'WindowBA is GTinitializedfixedR NumPyproxy,not originalCUDA/fullonlineVO. Refinedpixelarm freezes olddepthsamples.',
            'Tracking/depth/spatialselection interact; no unique additive percentage assigned. Randommatchedcontrol weakens a puretracker-superiority claim.'],
        grant=load('grant.json'),source_SHA256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in (ROOT/'tools/m3ed_root_cause').glob('*.py')})
    assert result['registered_diagnostics']==48
    assert all(r['cost_final']<=r['cost_initial']+1e-6 for r in window['rows']+extra['rows'])
    assert len({(r['window'],r['birth'],r['target'],r['variant']) for r in load('translation-pairs.json')})==len(load('translation-pairs.json'))
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps({k:v for k,v in build().items() if k in ('registered_diagnostics','status','moving_windows','common_motion_pairs')}))
