import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(n):
    return list(csv.DictReader(open(n+'.csv')))
teal='#087d74'
navy='#16314b'
red='#b34223'
grey='#496077'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':navy,'font.size':10,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(11,6),facecolor='white')
fig.text(.055,.923,'Соседи помогают оценить риск промаха точки',fontsize=20,weight='bold')
fig.text(.055,.858,'TWIG   /   M3ED     •     По трём автомобильным записям обучили модель, на Tree Tunnel проверили',fontsize=11,color=grey)
ax=fig.add_axes([.09,.29,.36,.4])
b=read('buckets')
z=[r for r in b if r['route']=='m3ed' and int(r['bin'])>0]
for k,color,label,dx in [('observed',teal,'По эталону',-.17),('predicted','#97b4ca','Прогноз',.17)]:
    v=[]
    for i in range(4):
        rows=z[4*i:4*i+4]
        v.append(100*np.average([float(r['cross_'+k]) for r in rows],weights=[int(r['n']) for r in rows]))
    ax.bar(np.arange(4)+dx,v,.32,color=color,label=label)
    for i,y in enumerate(v):ax.text(i+dx,y+.6,f'{y:.1f}'.replace('.',','),ha='center',fontsize=9)
ax.set_xticks(range(4),['≤ 0,2','0,2–0,4','0,4–0,7','> 0,7'])
ax.set_ylim(0,34)
ax.set_yticks([0,10,20,30],['0','10%','20%','30%'])
ax.tick_params(length=0)
ax.grid(axis='y',color='#e4eaef')
ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper left',fontsize=9)
fig.text(.055,.752,'Поперечный остаток больше 1 пикселя',fontsize=12,weight='bold')
fig.text(.055,.208,'Расхождение точки с прогнозом соседей, пикс.',color=grey)
ax=fig.add_axes([.663,.29,.27,.4])
rows=[r for r in read('metrics') if r['model']=='centre'][:4]
v=[float(r['ape_pct']) for r in rows]
ax.barh(range(4),v,color=[teal if u<0 else red for u in v],height=.48)
ax.set_yticks(range(4),['Tree Tunnel','Ponds Short','Ponds Long','Sand'])
ax.invert_yaxis()
ax.axvline(0,color=grey,lw=.8)
ax.set_xlim(-3,1.5)
ax.set_xticks([-2,-1,0,1],['−2%','−1%','0','+1%'])
ax.tick_params(length=0)
for i,y in enumerate(v):
    ax.text(y+np.sign(y)*.07,i,f'{y:+.2f}%'.replace('.',','),ha='right' if y<0 else 'left',va='center',fontsize=10)
fig.text(.54,.752,'Изменение APE относительно TWIG',fontsize=12,weight='bold')
fig.text(.54,.208,'Левее нуля — ошибка траектории уменьшилась.',color=grey)
fig.text(.055,.096,'Слева 37 472 соответствия с локальным прогнозом. Справа для каждого теста исключена вся его запись из обучения.',fontsize=9,color=grey)
fig.text(.055,.054,'Обе записи Ponds исключались вместе. В Tree Tunnel основной граф CoTracker3, в остальных трёх — инициализация KLT.',fontsize=9,color=grey)
fig.savefig('TWIG-likelihood.pdf')
fig.savefig('preview.png',dpi=115)
