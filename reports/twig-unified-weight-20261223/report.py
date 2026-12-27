import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np,csv
from pathlib import Path
N='#142D42'; G='#007565';O='#B44C23';S='#50677B';B='#3862AA';L='#DFE8ED';P='#8b5393'
mpl.rcParams.update({'font.size':9,'text.color':N,'axes.labelcolor':S,'xtick.color':S,'ytick.color':S,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':L,'grid.linewidth':.6,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlecolor':N})
def read(n):
    with open(n+'.csv')as f:return list(csv.DictReader(f))
def arr(rows,k):return np.array([float(row[k])for row in rows])
def fmt(v,k=2):return f'{v:.{k}f}'.replace('.',',').replace('-','−')
def tx(x,y,s,c=N,size=11,b=False,**kw):
    return f.text(x,y,s,color=c,fontsize=size,weight='bold' if b else 'normal',va='top',linespacing=1.44,**kw)
def ax(*a):return f.add_axes(a)
from matplotlib.ticker import FuncFormatter
routes={'m3ed':'Tree Tunnel','summer':'FoMo лето','winter':'FoMo зима','rosario':'Rosario','park':'ROVER Park','garden':'ROVER Garden'}
rows=[r for r in read('summary') if r['route'] in routes]
f=plt.figure(figsize=(12,7.1))
tx(.055,.949,'TWIG   /   BALANCED OBSERVER                                      ПРОВЕРКА НА СОХРАНЁННЫХ ТРАЕКТОРИЯХ',G,10,True)
tx(.055,.882,'Что меняется, когда в оптимизацию попадает больше точек',N,18,True)
tx(.055,.809,'Изменение APE относительно исходного отбора, %. Слева от нуля ошибка уменьшилась.',S,11)
for x,title,key,xlim,ticks in [(.197,'Только веса','empirical',(-6,18),[-5,0,5,10,15]),(.454,'Только отбор','base_all',(-14,110),[0,25,50,75,100]),(.712,'Веса и отбор','empirical_all',(-14,110),[0,25,50,75,100])]:
    tx(x,.73,title,N,12,True)
    a=ax(x,.338,.221,.348)
    a.grid(False); a.xaxis.grid(True);a.axvline(0,color=S,lw=.9)
    v=100*(arr(rows,key)/arr(rows,'base')-1)
    y=np.arange(len(rows))
    a.barh(y,v,height=.48,color=[O if i>0 else G for i in v])
    a.set_yticks(y,[routes[r['route']]for r in rows]if key=='empirical'else ['']*6,fontsize=10,color=N)
    a.set_xlim(xlim);a.set_xticks(ticks);a.set_ylim(5.5,-.5)
    for k,i in enumerate(v):
        a.annotate(fmt(i,2 if abs(i)<.1 else 1),(i,k),xytext=(3 if i>=0 else -3,0),textcoords='offset points',ha='left' if i>=0 else 'right',va='center',color=N,fontsize=9)
f.add_artist(plt.Line2D([.055,.945],[.268,.268],color=L,transform=f.transFigure))
tx(.055,.233,'Tree Tunnel   /   92 → 397 соответствий на окно',N,11,True)
tx(.055,.18,'При исходных весах ошибка угла за 2 с снизилась\nс 0,431° до 0,389°. Ошибка длины перемещения\nвыросла с 0,514 до 0,525 м. Обе метрики — RMSE.',S,10)
tx(.535,.233,'Контроль с перестановкой весов',N,11,True)
tx(.535,.18,'На расширенном наборе Tree Tunnel получили 1,233 м.\nВ 13 из 20 перестановок внутри пар кадров APE была\nещё ниже. Польза привязки веса к точке не доказана.',S,10)
f.savefig('TWIG.pdf')
