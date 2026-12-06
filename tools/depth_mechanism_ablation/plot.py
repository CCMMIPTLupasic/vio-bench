"""Standalone scientific figure from completed, common-support outcomes."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-mechanism-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'
def build(a):
 if len(a['runs'])<3:return
 fig,axes=plt.subplots(1,2,figsize=(11,4.8))
 orders={'m3ed':['native','range_only','geometry_first'],'terrasentia':[f'{f}_s{s}' for s in (0,1) for f in ('native','mono_init','mono_prior','mono_both')]}
 colors={'native':'#939ca3','range_only':'#c5813a','geometry_first':'#238779','mono_init':'#3785b4','mono_prior':'#926ab6','mono_both':'#238779'}
 for ax,case in zip(axes,('m3ed','terrasentia')):
  lookup={r['variant']:r for r in a['runs'] if r['case']==case};rows=[lookup[k] for k in orders[case] if k in lookup]
  if not rows:ax.set_axis_off();continue
  labels=[r['variant'] for r in rows];values=[r['APE_common_m'] for r in rows]
  ax.barh(range(len(rows)),values,color=[colors[r['family']] for r in rows]);ax.set_yticks(range(len(rows)),labels,fontsize=8);ax.invert_yaxis()
  maximum=max(values);ax.set_xlim(0,maximum*1.24)
  for i,v in enumerate(values):ax.text(v+maximum*.018,i,f'{v:.4f}',va='center',fontsize=8)
  ax.set_xlabel('APE RMSE, м');ax.set_title(f'{case} · {rows[0]["GT_common"]} общих GT');ax.spines[['top','right']].set_visible(False)
 fig.suptitle('Отдельные вмешательства в глубину · одно SE(3), масштаб 1 · n=1 на вариант/seed',fontsize=11)
 fig.tight_layout();plt.rcParams['svg.fonttype']='none';fig.savefig(D/'interventions.svg');fig.savefig(D/'interventions.png',dpi=130);plt.close(fig)
 temporal(a)


def temporal(a):
 """Same-support SE3 paths and error curves; no additional fit per time bin."""
 fig,axes=plt.subplots(2,2,figsize=(12,8));summary={}
 for column,case in enumerate(('m3ed','terrasentia')):
  runs=[r for r in a['runs'] if r['case']==case and r['seed']==0]
  if not runs:continue
  arrays={r['variant']:np.loadtxt(R/r['source'].replace('result.json','gyro_online/heading/matched_position_eval.txt'),ndmin=2)[:,:7] for r in runs}
  support=set.intersection(*(set(np.round(x[:,0],6)) for x in arrays.values()));times=np.array(sorted(support));truth=None;summary[case]={}
  for name,x in arrays.items():
   lookup={t:i for i,t in enumerate(np.round(x[:,0],6))};rows=x[[lookup[t] for t in times]];est=rows[:,1:4];gt=rows[:,4:7]
   if truth is None:
    truth=gt;axes[0,column].plot(gt[:,0],gt[:,1],color='black',lw=2,label='GT reference')
   np.testing.assert_allclose(gt,truth,atol=1e-8,rtol=0)
   centered=est-est.mean(0);target=gt-gt.mean(0);u,_,v=np.linalg.svd(centered.T@target);q=u@np.diag([1,1,np.linalg.det(u@v)])@v;aligned=centered@q+gt.mean(0)
   errors=np.linalg.norm(aligned-gt,axis=1);elapsed=times-times[0]
   axes[0,column].plot(aligned[:,0],aligned[:,1],label=name,lw=1,alpha=.8);axes[1,column].plot(elapsed,errors,label=name,lw=1,alpha=.8)
   bins=[]
   for ids in np.array_split(np.arange(len(times)),4):
    bins.append(dict(start_s=float(elapsed[ids[0]]),end_s=float(elapsed[ids[-1]]),GT=len(ids),RMSE_m=float(np.sqrt(np.mean(errors[ids]**2)))))
   summary[case][name]=dict(protocol='One global SE3, scale1; no refit per quarter; referenceXY is not established physical horizontal',quarters=bins)
  axes[0,column].set_title(f'{case}: проекция на reference X/Y');axes[0,column].set_xlabel('reference X, м');axes[0,column].set_ylabel('reference Y, м');axes[0,column].axis('equal')
  axes[1,column].set_title('Ошибка во времени после одного общего SE(3)');axes[1,column].set_xlabel('От первой общей GT, с');axes[1,column].set_ylabel('Ошибка позиции, м')
  for row in (0,1):axes[row,column].legend(fontsize=7);axes[row,column].spines[['top','right']].set_visible(False)
 fig.tight_layout();fig.savefig(D/'trajectory-diagnostics.svg');fig.savefig(D/'trajectory-diagnostics.png',dpi=130);plt.close(fig)
 (D/'temporal-diagnostic.json').write_text(json.dumps(summary,indent=2))
