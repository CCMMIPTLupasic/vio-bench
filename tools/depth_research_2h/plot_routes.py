"""Spatial views of completed runs on exactly the common support used for APE."""
import hashlib,json,os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-depth2h-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[2];D=R/'results/depth-research-2h-20261205'


def build():
 a=json.loads((R/'results/depth-research-5h-20261204/analysis.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(11,4.7));proof=[]
 labels=('all','late','point_budget','birth_only')
 colors=('#969ca1','#4b85b6','#208873','#956ab5')
 for ax,case in zip(axes,('park','garden')):
  records=[r for r in a['runs'] if r['case']==case];loaded={}
  for r in records:
   out=(R/r['source']).parent/'gyro_online'/r['method']
   p=out/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt')
   loaded[r['label']]=(np.loadtxt(p,ndmin=2),p)
  support=None
  for arr,_ in loaded.values():
   times=set(np.round(arr[:,0],6));support=times if support is None else support&times
  times=np.array(sorted(support));truth=None;checks=[]
  for label,color in zip(labels,colors):
   if label not in loaded:continue
   arr,path=loaded[label];lookup={t:i for i,t in enumerate(np.round(arr[:,0],6))};rows=arr[[lookup[t] for t in times]]
   gt=rows[:,4:7];x=rows[:,1:4];xc=x-x.mean(0);yc=gt-gt.mean(0)
   u,_,v=np.linalg.svd(xc.T@yc);q=u@np.diag([1,1,np.linalg.det(u@v)])@v
   aligned=xc@q+gt.mean(0)
   rmse=float(np.sqrt(np.mean(np.sum((aligned-gt)**2,axis=1))))
   assert abs(rmse-a['paired'][case]['APE_SE3_m'][label])<1e-8
   if truth is None:
    truth=gt;ax.plot(gt[:,0],gt[:,1],color='#17232a',lw=2,alpha=.7,label='GT')
   else:np.testing.assert_allclose(gt,truth,atol=1e-8,rtol=0)
   ax.plot(aligned[::2,0],aligned[::2,1],color=color,lw=1.2,label=f'{label}: {rmse:.3f} м')
   checks.append(dict(label=label,APE_SE3_m=rmse,input=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  ax.set_aspect('equal',adjustable='datalim');ax.set_title(f'{case} · {len(times)} общих GT')
  ax.set_xlabel('X системы координат GT, м');ax.set_ylabel('Y системы координат GT, м')
  ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,framealpha=.9)
  proof.append(dict(case=case,GT=len(times),runs=checks))
 fig.suptitle('Park/Garden: один SE(3) на маршрут, масштаб фиксирован',fontsize=13)
 fig.tight_layout();plt.rcParams['svg.fonttype']='none'
 fig.savefig(D/'park-garden-trajectories.svg');fig.savefig(D/'park-garden-trajectories.png',dpi=130);plt.close(fig)
 (D/'trajectory-figure-checks.json').write_text(json.dumps(dict(cases=proof,projection='GT X/Y projection, physical vertical not asserted; APE is 3D; every second point plotted, all points evaluated'),indent=2))


if __name__=='__main__':build()
