"""Plot the measured changes. The reference trajectory is only used for scoring."""
import numpy as np
from scipy.spatial.transform import Rotation
from ape_metric import norm,align,pairs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summary import read
teal='#087c70'
navy='#102941'
orange='#bd4c23'
muted='#465f77'
bg='#eff4f7'
plt.rcParams.update({'text.color':navy,'xtick.color':muted,'ytick.color':navy,'font.size':10,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(11.5,7.8))
fig.text(.055,.939,'Общая поперечная ошибка пары кадров',fontsize=20,weight='bold')
fig.text(.055,.887,'M3ED   /   Tree Tunnel     •     У 993 поз APE снизилась на 6,4%. Относительная ошибка масштаба выросла.',fontsize=11,color=muted)
ax=fig.add_axes([.09,.575,.86,.215])
ax.grid(axis='y',color='#dfe6ea')
z=np.load('data/m3ed.npz')
for mode,color,label in [('both',orange,'Пара и область по обеим осям'),('base',muted,'TWIG'),('pair_cross',teal,'Пара только поперёк')]:
    p=np.load('ct/m3ed-'+mode+'.npz')['path']
    j,i=pairs(p[:,0],z['gt'])
    gt=z['gt'][i,1:4]
    est=p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(z['lever'])
    error=norm(align(est,gt)-gt)
    ax.plot(p[j,0]-p[0,0],error,c=color,label=label,lw=1.6)
ax.set_xlim(0,120)
ax.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1,1))
ax.tick_params(length=0)
fig.text(.055,.813,'Ошибка позиции, м',weight='bold',fontsize=12)
ax.set_xlabel('Время от первой публикации, с',color=muted)
fig.text(.055,.433,'Какая часть модели изменила APE',weight='bold',fontsize=13)
fig.text(.565,.433,'Перенос на автомобильные записи',weight='bold',fontsize=13)
rows=read('metrics')
def metric(n,m,key):
    return float(next(r[key] for r in rows if r['route']==n and r['model']==m))
ax=fig.add_axes([.26,.15,.23,.24])
values=[metric('m3ed',m,'ape') for m in ['centre','mean_only','cov_only','both','direct_both','pair_cross']]
ax.barh(range(6),values,color=[muted,muted,orange,orange,muted,teal],height=.62)
ax.set_yticks(range(6),['Независимые точки','Только оценка движения','Только ковариация','Полная модель','Прямая передача σ','Пара только поперёк'])
ax.invert_yaxis()
ax.set_xlim(0,3.55)
ax.set_xticks([])
ax.tick_params(length=0)
for i,v in enumerate(values):ax.text(v+.07,i,f'{v:.3f} м'.replace('.',','),va='center',fontsize=9)
ax=fig.add_axes([.67,.15,.275,.24])
routes=['m3ed','klt-ponds','klt-long','klt-sand']
for dy,key,color,label in [(-.16,'ape_pct',teal,'APE'),(.16,'scale_rms_pct',orange,'Ошибка масштаба')]:
    v=[metric(n,'pair_cross',key)for n in routes]
    ax.barh(np.arange(4)+dy,v,color=color,height=.29,label=label)
    for i,x in enumerate(v):ax.text(x+(.15 if x>=0 else -.15),i+dy,f'{x:+.2f}%'.replace('.',','),va='center',ha='left' if x>=0 else 'right',fontsize=9)
ax.axvline(0,color=muted,lw=.7)
ax.set_yticks(range(4),['Tree Tunnel','Ponds Short','Ponds Long','Sand'])
ax.set_xlim(-9.8,7.4)
ax.invert_yaxis()
ax.set_xticks([])
ax.tick_params(length=0)
ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.39,.02),fontsize=9)
fig.text(.055,.077,'Справа показано изменение относительно TWIG для общей поперечной ошибки пары. Отрицательные значения означают улучшение.',fontsize=9,color=muted)
fig.text(.055,.04,'Масштаб оценён по длине перемещения за 10 с. На Tree Tunnel основной граф CoTracker3, на остальных записях инициализация KLT.',fontsize=9,color=muted)
fig.savefig('TWIG-hierarchy.pdf')
fig.savefig('preview.png',dpi=95)
