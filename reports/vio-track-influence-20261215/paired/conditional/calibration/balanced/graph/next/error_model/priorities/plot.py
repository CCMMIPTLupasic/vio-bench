from diagnose import *
import style as s
import matplotlib.pyplot as plt
from style import fmt,navy,blue,teal,muted,light,gold
with open('lengths.csv') as f:l=list(csv.DictReader(f))
with open('oracle.csv') as f:o=list(csv.DictReader(f))
def vals(v):
 def m(label,k):
    return float(next(r['ape'] for r in l if r['variant']==v and r['orientation']==label and int(r['block'])==k))
 return [m('TWIG',0),float(next(r['ape'] for r in o if r['variant']==v and r['orientation']=='yaw')),m('TWIG',8),m('tilt',0),m('tilt',8),m('full',8)]
fig,ax=plt.subplots(figsize=(11.5,6.1))
fig.subplots_adjust(left=.342,right=.925,bottom=.228,top=.76)
fig.text(.045,.908,'M3ED Tree Tunnel  /  вклад наклона и длины шага',fontsize=20,weight='bold')
fig.text(.045,.844,'APE, м. В каждой строке подставляем указанные данные из эталона. Меньше — лучше.',fontsize=12,color=muted)
x=np.arange(6)
ax.set_yticks(x,['Исходный TWIG','Только курс','Только длина перемещения','Только наклон','Наклон и длина перемещения','Вся ориентация и длина'])
for j,v in enumerate(['main','wide']):
 y=x+(j-.5)*.352;values=vals(v);c=[teal,blue][j]
 ax.barh(y,values,height=.31,color=c,label=['100 точек','121 точка'][j])
 for a,b in zip(y,values):ax.text(b+.02,a,fmt(b),color=c,ha='left',va='center',size=10,weight='bold')
ax.set_xlim(0,1.71);ax.invert_yaxis();ax.set_xticks([]);ax.legend(loc='lower right',frameon=False,bbox_to_anchor=(1,.01))
fig.text(.045,.12,'Наклон включает крен и тангаж. Для проверки длины каждые 8 кадров (0,96 с) масштабируем перемещения\nтак, чтобы расстояние между концами участка совпало с эталонным. Все подстановки выполнены после прогона.',color=muted,fontsize=10.6,linespacing=1.5)
fig.savefig('twig-priorities.pdf')
fig.savefig('twig-priorities.png',dpi=105)
