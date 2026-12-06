"""Saved causal gains: freeze-prefix replay and local displacement-scale plots."""
import csv,hashlib,json,os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-sparse-scale-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import metrics
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205';O=R/'results/depth-research-5h-20261204/gpu/jobs/m3ed/live_all/full'


def windows(a):
 out=[];t=a[:,0];span=t[-1]-t[0]
 for start in t[0]+np.arange(0,span-3+1e-8,3):
  ends=np.array([start,start+3]);est=np.array([np.interp(ends,t,a[:,i]) for i in range(1,4)]).T;gt=np.array([np.interp(ends,t,a[:,i]) for i in range(4,7)]).T
  de=float(np.linalg.norm(est[1]-est[0]));dg=float(np.linalg.norm(gt[1]-gt[0]));valid=dg>=1 and de>=.1
  out.append(dict(start_s=float(start),end_s=float(start+3),center_s=float(start+1.5),estimated_chord_m=de,GT_chord_m=dg,valid=valid,required_scale_GT_diagnostic=dg/de if valid else None))
 return out


def build():
 rawpath=O/'gyro_online/heading/traj_tum.txt';gainpath=O/'gyro_online/heading_scaled/scale_updates.jsonl';raw=np.loadtxt(rawpath,ndmin=2);scaled=np.loadtxt(O/'gyro_online/heading_scaled/traj_tum.txt',ndmin=2);updates=[json.loads(s) for s in gainpath.read_text().splitlines()];ut=np.array([u['applied_after'] for u in updates]);ug=np.array([u['gain'] for u in updates]);index=np.searchsorted(ut,raw[:,0]-1e-7,side='right')-1
 base=np.loadtxt(O/'gyro_online/heading/matched_position_eval.txt',ndmin=2)[:,:7];saved=json.loads((O/'result.json').read_text());replays={};gains={};samples={};summary={}
 # score_frontend stores aligned positions, not raw world positions. Recover
 # that rigid coordinate transform for evaluation only; replay stays in raw world.
 interp=np.array([np.interp(base[:,0],raw[:,0],raw[:,i]) for i in range(1,4)]).T
 x=interp-interp.mean(0);y=base[:,1:4]-base[:,1:4].mean(0);u,_,v=np.linalg.svd(x.T@y);evaluation_rotation=u@np.diag([1,1,np.linalg.det(u@v)])@v
 np.testing.assert_allclose(x@evaluation_rotation,y,atol=1e-8,rtol=0)
 for name,count in [('raw',0),('dynamic',None),('freeze_after1',1),('freeze_after3',3),('freeze_after5',5),('first_proposal',-1)]:
  ids=index.copy()
  if count is not None:ids=np.minimum(ids,count-1)
  gain=np.where(ids>=0,ug[np.maximum(ids,0)],1.)
  if name=='first_proposal':gain=np.where(index>=0,float(np.clip(updates[0]['proposal'],.8,1.25)),1.)
  p=raw[:,1:4].copy();p[1:]=p[0]+np.cumsum(np.diff(p,axis=0)*gain[1:,None],axis=0)
  if name=='dynamic':np.testing.assert_allclose(p,scaled[:,1:4],atol=2e-5,rtol=0)
  a=base.copy();a[:,1:4]+=np.array([np.interp(a[:,0],raw[:,0],p[:,i]-raw[:,i+1]) for i in range(3)]).T@evaluation_rotation
  q=metrics(a[:,1:4],a[:,4:7]);summary[name]=dict(**q,GT=len(a),frozen_after_update=count,freeze_time_s=float(ut[count-1]) if count else None,frozen_gain=float(ug[count-1]) if count else None)
  if name=='first_proposal':summary[name].update(frozen_after_update=1,freeze_time_s=float(ut[0]),frozen_gain=float(gain[-1]),scope='Exploratory amendment: first proposal directly, no log-smoothing; no GT chosen gain')
  if name=='dynamic':assert abs(q['APE_m']-saved['methods']['heading_scaled']['common_gt_ape_se3_m'])<2e-5
  traj=raw.copy();traj[:,1:4]=p;np.savetxt(D/f'scale-replay-{name}.txt',traj,fmt='%.10f');replays[name]=a;gains[name]=gain;samples['replay_'+name]=windows(a)
 for path in (D/'gpu/jobs/m3ed').glob('*/full/gyro_online/heading/matched_position_eval.txt'):
  name=path.parts[-5];a=np.loadtxt(path,ndmin=2)[:,:7];samples['graph_'+name]=windows(a)
 with (D/'scale-windows.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['variant','start_s','end_s','center_s','estimated_chord_m','GT_chord_m','valid','required_scale_GT_diagnostic']);writer.writeheader()
  for name,rows in samples.items():
   for row in rows:writer.writerow(dict(variant=name,**row))
 histories={}
 for name,rows in samples.items():
  values=np.array([r['required_scale_GT_diagnostic'] for r in rows if r['valid']]);histories[name]=dict(windows=len(rows),valid_windows=len(values),median=float(np.median(values)) if len(values) else None,p10=float(np.quantile(values,.1)) if len(values) else None,p90=float(np.quantile(values,.9)) if len(values) else None)
  folder=D/'scale-by-run'/name;folder.mkdir(parents=True,exist_ok=True)
  (folder/'windows.json').write_text(json.dumps(dict(windows=rows,statistics=histories[name],scope='GT diagnostic only,3s nonoverlap; not calibration state or estimator input'),indent=2))
  fig,ax=plt.subplots(1,2,figsize=(10,3.8));good=[r for r in rows if r['valid']]
  ax[0].plot([r['center_s']-raw[0,0] for r in good],[r['required_scale_GT_diagnostic'] for r in good],'.-');ax[0].axhline(1,color='black',ls=':');ax[0].set_xlabel('От первой опубликованной позы, с');ax[0].set_ylabel('GT chord / estimated chord')
  ax[1].hist(values,bins=20);ax[1].axvline(1,color='black',ls=':');ax[1].set_xlabel('Локальный требуемый масштаб');ax[1].set_ylabel('Число окон');fig.suptitle(name+' · только GT-диагностика, 3с окна');fig.tight_layout();fig.savefig(folder/'scale.png',dpi=120);plt.close(fig)
 fig,axes=plt.subplots(3,1,figsize=(12,11));t=raw[:,0]-raw[0,0]
 for name in ('dynamic','freeze_after3','freeze_after5','first_proposal'):axes[0].step(t,gains[name],where='post',label=name)
 axes[0].axhline(1,color='black',ls=':',label='Без выходной коррекции g=1');axes[0].set_ylabel('Применённый gain');axes[0].set_title('Выходной коэффициент · только прошлые стереоокна · не calibration state');axes[0].legend(fontsize=8)
 selected=['replay_raw','replay_dynamic','replay_first_proposal']+[k for k in samples if k.startswith('graph_')]
 for name in selected:
  rows=[r for r in samples[name] if r['valid']];axes[1].plot([r['center_s']-raw[0,0] for r in rows],[r['required_scale_GT_diagnostic'] for r in rows],'.-',lw=1,ms=3,label=name)
 axes[1].axhline(1,color='black',ls=':');axes[1].set_xlabel('От первой опубликованной позы, с');axes[1].set_ylabel('GT chord / estimated chord');axes[1].set_title('Локальный требуемый масштаб · 3с без перекрытия · GT только диагностика');axes[1].legend(fontsize=7,ncol=2)
 allvalues=[r['required_scale_GT_diagnostic'] for k in selected for r in samples[k] if r['valid']];lo=min(.5,min(allvalues));hi=max(1.5,max(allvalues));bins=np.linspace(lo,hi,51)
 for name in selected:axes[2].hist([r['required_scale_GT_diagnostic'] for r in samples[name] if r['valid']],bins=bins,histtype='step',label=name)
 axes[2].axvline(1,color='black',ls=':');axes[2].set_xlabel('Локальный требуемый масштаб, GT-диагностика');axes[2].set_ylabel('Количество окон');axes[2].set_title('Гистограмма окон · все допустимые значения сохранены');axes[2].legend(fontsize=7,ncol=2)
 for ax in axes:ax.spines[['top','right']].set_visible(False)
 fig.tight_layout();plt.rcParams['svg.fonttype']='none';fig.savefig(D/'scale-diagnostic.svg');fig.savefig(D/'scale-diagnostic.png',dpi=130);plt.close(fig)
 result=dict(replays=summary,window_statistics=histories,updates=updates,scope='Offline causal replay of saved live_all rawposes+stereo gains. Warmup identical to dynamic until selected update; then freeze. No GT in chosen coefficients. GT window ratios are diagnostics,not method/calibration state. Pose/frame inputs unchanged. Replay wall is not full frontend runtime.',source_SHA256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (rawpath,gainpath,O/'gyro_online/heading/matched_position_eval.txt')})
 result['window_samples']=samples
 result['first_published_pose_time_s']=float(raw[0,0])
 result['source_SHA256'][str(Path(__file__).relative_to(R))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 (D/'scale-diagnostic.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':print(json.dumps(build()['replays'],indent=2))
