"""One method's position error and GT displacement chords; no attitude GT or fitting."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evo.core.sync import matching_time_indices
p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--reference-snapshot',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--repo',required=True);p.add_argument('--out',required=True);a=p.parse_args();sys.path.insert(0,a.repo)
from tools.native_joint.evaluation import sensor_positions
s=Path(a.snapshot);e=Path(a.evaluation);ref=Path(a.reference_snapshot);out=Path(a.out);out.mkdir(exist_ok=False,parents=True);data=json.loads((e/'results.json').read_text());by={r['case']:r for r in data['rows']};cases=['m3ed','winter','summer','rosario','garden','park'];summary=[]
fig,axes=plt.subplots(2,3,figsize=(15,8));fig.subplots_adjust(top=.88,hspace=.38,wspace=.3);fig.suptitle('Joint method: position error over time (SE3, scale1)',x=.07,ha='left',fontsize=18)
for case,ax in zip(cases,axes.flat):
 key='m3ed-restored-full' if case=='m3ed' else 'park-budgeted' if case=='park' and by.get('park-budgeted',{}).get('status')=='evaluated' else case+'-full';r=by.get(key,{})
 if r.get('status')!='evaluated':ax.axis('off');continue
 m=json.loads((e/(key+'.json')).read_text());source=m['trajectory_sources']['joint'];tr=np.loadtxt(s/source['path'],ndmin=2);points=sensor_positions(tr,m['lever_in_output_frame_m']);cfg=json.loads((s/'configs'/('m3ed-restored.json' if case=='m3ed' else case+'.json')).read_text());origin=cfg['bias_available_after_s']-7.;gt=np.loadtxt(ref/'references'/case/('reference/gt.txt' if case in ['winter','summer'] else 'gt_tum.txt'),ndmin=2);ii,jj=matching_time_indices(gt[:,0],points[:,0],max_diff=.08);unique={}
 for i,j in zip(ii,jj):
  candidate=(abs(gt[i,0]-points[j,0]),i)
  if j not in unique or candidate<unique[j]:unique[j]=candidate
 association={i:j for j,(_,i) in unique.items()};shared=np.searchsorted(gt[:,0],m['primary']['common_GT_timestamps_s']);indices=np.array([association[i] for i in shared]);T=m['primary']['variants']['joint'];R=np.asarray(T['rotation']);aligned=np.einsum('ni,ji->nj',points[indices,1:4],R)+T['translation_m'];error=np.linalg.norm(aligned-gt[shared,1:4],axis=1);assert abs(np.sqrt(np.mean(error**2))-T['ape_rmse_m'])<1e-8
 ax.plot(points[indices,0]-origin,error,color='#ab4f39',lw=1.3);ax.set_title(key,loc='left');ax.set_xlabel('Time from input start, s');ax.set_ylabel('Position error, m');ax.grid(alpha=.2)
 secondary=m['timing_sensitivity'];chords=[]
 if secondary.get('available'):
  t=np.asarray(secondary['timestamps_s']);g=np.asarray(secondary['GT_positions_m']);idx=np.searchsorted(points[:,0],t);assert np.array_equal(points[idx,0],t);estimated=np.einsum('ni,ji->nj',points[idx,1:4],R)
  starts=np.searchsorted(t,np.arange(t[0],t[-1]-2.,2.))
  for i in starts:
   j=int(np.searchsorted(t,t[i]+2.));j=min(j,len(t)-1)
   if abs(t[j]-t[i]-2.)>.3:continue
   dg=g[j]-g[i];de=estimated[j]-estimated[i];distance=np.linalg.norm(dg);length=np.linalg.norm(de)
   if distance<.5 or length<1e-8:continue
   angle=float(np.degrees(np.arccos(np.clip(dg@de/(distance*length),-1,1))));chords.append(dict(end_s=float(t[j]-origin),GT_chord_m=float(distance),estimated_to_GT_chord_ratio=float(length/distance),displacement_direction_error_deg=angle))
 bins=[]
 for lo,hi in [(0.,60.),(60.,120.),(120.,1e12)]:
  active=[c for c in chords if lo<c['end_s']<=hi]
  if active:bins.append(dict(start_s=lo,end_s=None if hi>1e10 else hi,chords=len(active),median_chord_ratio=float(np.median([c['estimated_to_GT_chord_ratio'] for c in active])),median_displacement_direction_error_deg=float(np.median([c['displacement_direction_error_deg'] for c in active]))))
 row=dict(case=key,APE_m=T['ape_rmse_m'],position_error_series=dict(time_s=(points[indices,0]-origin).tolist(),error_m=error.tolist()),chords=chords,bins=bins,scope='Primary nearest position error; secondary disjoint2s displacement chords with GTdistance>=.5m and bounded GTinterpolation<=.3s; full-route SE3 rotation, not GT attitude and not causal error attribution');(out/(case+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False));summary.append({k:row[k] for k in ['case','APE_m','bins']})
fig.savefig(out/'position-error-time.png',dpi=150);fig.savefig(out/'position-error-time.pdf');plt.close(fig);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
fig,axes=plt.subplots(2,3,figsize=(15,8));fig.subplots_adjust(top=.85,bottom=.10,hspace=.38,wspace=.3)
fig.suptitle('Estimated / GT displacement over disjoint 2-second windows',x=.07,ha='left',fontsize=18)
fig.text(.07,.90,'GT displacement >= 0.5 m; bounded GT interpolation <= 0.3 s. This is a motion diagnostic, not gyro error or a fitted scale.',fontsize=10)
detail=[]
for case,ax in zip(cases,axes.flat):
 path=out/(case+'.json')
 if not path.exists():ax.axis('off');continue
 row=json.loads(path.read_text());chords=row['chords']
 if not chords:ax.axis('off');continue
 x=[c['end_s'] for c in chords];y=[c['estimated_to_GT_chord_ratio'] for c in chords]
 ax.plot(x,y,'o-',markersize=3,color='#3276ae',lw=1);ax.axhline(1,color='black',linestyle=':',lw=1)
 ax.set_title(row['case']+(' *' if case in ['garden','park'] else ''),loc='left');ax.set_xlabel('Window end from input start, s');ax.set_ylabel('Estimated / GT displacement');ax.grid(alpha=.2)
 assert np.all(np.isfinite(y)) and min(y)>=0
 detail.append(dict(case=row['case'],samples=len(chords),ratio_quantiles=dict(zip(['minimum','p10','median','p90','maximum'],np.quantile(y,[0,.1,.5,.9,1]).tolist())),smallest_ratio_windows=sorted(chords,key=lambda c:c['estimated_to_GT_chord_ratio'])[:5]))
fig.text(.07,.025,'* ROVER: recorded prism lever convention remains unverified. Curves do not identify the cause of the error.',fontsize=10)
fig.savefig(out/'displacement-ratio-time.png',dpi=150);fig.savefig(out/'displacement-ratio-time.pdf');plt.close(fig)
(out/'displacement-diagnostics.json').write_text(json.dumps(detail,indent=2,allow_nan=False))
