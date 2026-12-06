import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-sparse-stereo-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import D,R

def build(a):
 if not a['runs']:return
 lookup={r['variant']:r for r in a['runs']};runs=[lookup[v] for v in ('native','common_sgbm','common_sparse','sparse_fill') if v in lookup]
 colors={'native':'#929c9f','common_sgbm':'#b48466','common_sparse':'#278377','sparse_fill':'#337eb3'}
 fig,axes=plt.subplots(1,3,figsize=(14,4.7))
 axes[0].barh(range(len(runs)),[r['APE_m'] for r in runs],color=[colors[r['variant']] for r in runs]);axes[0].set_yticks(range(len(runs)),[r['variant'] for r in runs]);axes[0].invert_yaxis();axes[0].set_xlabel('APE RMSE, м · SE(3), scale1');axes[0].set_title('Сравнение на общей GT')
 for i,r in enumerate(runs):axes[0].text(r['APE_m'],i,f' {r["APE_m"]:.3f}',va='center',fontsize=8)
 axes[0].set_xlim(0,max(r['APE_m'] for r in runs)*1.25)
 for i,r in enumerate(runs):
  p=R/r['source'].replace('result.json','gyro_online/heading/matched_position_eval.txt');z=np.loadtxt(p,ndmin=2);x=z[:,1:4];gt=z[:,4:7];xc=x-x.mean(0);yc=gt-gt.mean(0);u,_,v=np.linalg.svd(xc.T@yc);q=u@np.diag([1,1,np.linalg.det(u@v)])@v;aligned=xc@q+gt.mean(0)
  if i==0:axes[1].plot(gt[:,0],gt[:,1],color='black',lw=2,label='GT reference')
  axes[1].plot(aligned[:,0],aligned[:,1],color=colors[r['variant']],label=r['variant'],lw=1)
 axes[1].set_xlabel('reference X, м');axes[1].set_ylabel('reference Y, м');axes[1].set_title('Проекция · оси не объявлены горизонталью');axes[1].axis('equal');axes[1].legend(fontsize=7)
 axes[2].barh(range(len(runs)),[r['oracle_scale'] for r in runs],color=[colors[r['variant']] for r in runs]);axes[2].set_yticks(range(len(runs)),[r['variant'] for r in runs]);axes[2].invert_yaxis();axes[2].axvline(1,color='black',lw=1);axes[2].set_xlabel('GT-fitted scale · только диагностика');axes[2].set_title('Сохраняется ли смещение масштаба?')
 for ax in axes:ax.spines[['top','right']].set_visible(False)
 fig.suptitle(f'M3ED · {a["GT_common"]} общих GT · n=1 на вариант · SP/CT3 кеш',fontsize=12);fig.tight_layout();plt.rcParams['svg.fonttype']='none';fig.savefig(D/'comparison.svg');fig.savefig(D/'comparison.png',dpi=130);plt.close(fig)
