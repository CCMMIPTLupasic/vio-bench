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
def start(cat,title,subtitle):
    global f,i
    i+=1;f=plt.figure(figsize=(9.4,11.8))
    tx(.062,.959,'TWIG-VIO    /    '+cat,G,10,True)
    tx(.94,.959,'22 ДЕК 2026     •     '+str(i).zfill(2),S,9,True,ha='right')
    tx(.06,.918,title,N,20,True);tx(.062,.872,subtitle,S,11)
    f.add_artist(mpl.lines.Line2D([.062,.94],[.057,.057],transform=f.transFigure,c=L,lw=.8))
    tx(.062,.044,'Статичные сцены за городом     /     TWIG Balanced Observer',S,8.5)
    tx(.94,.044,'TWIG   ·   '+str(i).zfill(2),S,8.5,True,ha='right')
def finish():
    f.canvas.draw()
    for t in f.texts:
        box=t.get_window_extent().transformed(f.transFigure.inverted())
        if box.x1>.967 or box.x0<.04:print('OVER',i,round(box.x1,3),t.get_text()[:88])
    pdf.savefig(f,dpi=176);plt.close(f)
def note(y,h,s):
    tx(.062,y,h,G,12,True);tx(.062,y-.033,s,N,10.6)
def metric(x,y,num,label,c=G):
    tx(x,y,num,c,20,True);tx(x,y-.04,label,S,10)
i=0
pdf=PdfPages('TWIG-conditional.pdf')
start('УСЛОВНАЯ ОШИБКА ТРЕКЕРА','Когда можно оценить ошибку глубины',
      'У всех выбранных точек может быть большой параллакс, но почти одинаковая глубина.\nТогда общий сдвиг стерео трудно отличить от изменения длины шага.')
tx(.062,.798,'Один набор точек, два диапазона глубин',N,13,True)
tx(.062,.756,'Синтетическая сцена, 12 повторов по 80 троек кадров. Проверили точное совпадение отбора\nдля каждой пары опытов. Сохранили движение и шум, изменили разброс диспаратностей.',S,10.2)
z=read('spread')
a=ax(.145,.39,.395,.26)
a.set(xlim=(-.64,.64),ylim=(-.87,.87),xticks=[-.5,0,.5],yticks=[-.5,0,.5],xlabel='Истинный сдвиг, пикс.',ylabel='Оценка, пикс.')
a.plot([-.6,.6],[-.6,.6],ls='--',color=S)
for w,c in [(.5,O),(7,G)]:
    xx=[-.5,0,.5]
    means=[]
    for b in xx:
        vs=[float(r['b']) for r in z if float(r['width'])==w and r['support']=='moment' and float(r['bias'])==b]
        a.scatter(b+np.linspace(-.04,.04,len(vs)),vs,s=11,alpha=.43,c=c)
        means.append(np.mean(vs))
    a.plot(xx,means,lw=2,c=c,marker='o',ms=5)
tx(.59,.648,'━  Близкие глубины',O,11,True)
tx(.59,.607,'Разброс диспаратности 0,29 пикс.\nПри сдвиге +0,5 пикселя средняя\nоценка составила +0,03.',N,10.2)
tx(.59,.516,'━  Разные глубины',G,11,True)
tx(.59,.476,'Разброс 3,99 пикселя. Модель\nвосстановила +0,46 при сдвиге\n+0,5 и −0,46 при сдвиге −0,5.',N,10.2)
tx(.062,.32,'Пунктир показывает точное восстановление. Линии соединяют средние, точки — отдельные повторы.\nДля наглядности точки разнесены по горизонтали. Разброс — среднее стандартное отклонение.',S,9.7)
note(.248,'Как учли отбор',
     'Если истинное смещение близко к порогу, в выборку чаще попадают завышенные измерения.\nИспользуем распределение ошибки при условии, что трек прошёл порог. Для упрощённого\nдвижения вбок и точно известной глубины это усечённое нормальное распределение.')
tx(.062,.134,r'$p(y\mid y>t,\mu) = \dfrac{\varphi((y-\mu)/\sigma)}{\sigma\,\Phi((\mu-t)/\sigma)} \quad (y>t)$',B,12.5)
tx(.568,.133,'y — смещение, μ — прогноз, t — порог.\nφ и Φ — плотность и функция распределения\nстандартной нормальной величины.',S,9.3)
finish()
start('ПРОВЕРКА НА ЗАПИСЯХ','Отбор опор сужает диапазон глубин',
      'Сравнили разброс диспаратностей до и после отбора опор для движения. Для каждой тройки\nвычислили стандартное отклонение и взяли медиану по тройкам с принятой оценкой позы.')
tx(.062,.794,'Разброс измеренных диспаратностей, пикс.',N,13,True)
tx(.062,.75,'■  Все короткие треки KLT',S,10,True);tx(.46,.75,'■  Опоры движения',B,10,True)
a=ax(.241,.507,.67,.213)
labs=['Tree Tunnel','FoMo · лето','FoMo · зима','Rosario 03']
a.set(xlim=(0,11.8),ylim=(3.47,-.47),yticks=range(4),yticklabels=labs,xticks=[])
for j,r in enumerate(read('dispersion')):
    for offset,k,c in [(-.175,'all_std',S),(.175,'std',B)]:
        v=float(r[k])
        a.barh(j+offset,v,height=.3,color=c)
        a.text(v+.14,j+offset,fmt(v),va='center',color=c,weight='bold',size=9)
tx(.062,.481,'Разброс зависит также от шума и геометрии камеры. Сравнение имеет смысл внутри записи.',S,9.8)
tx(.062,.422,'Изменение APE при коррекции прямо в оценке движения',N,12.2,True)
a=ax(.241,.244,.67,.15)
a.set(xlim=(-5,17.5),ylim=(3.5,-.5),yticks=range(4),yticklabels=labs,xticks=[])
a.axvline(0,color=S,lw=.8)
for j,r in enumerate([x for x in read('results')if x['model']=='pose-quantile']):
    v=float(r['pct']);c=G if v<0 else O
    a.barh(j,v,height=.51,color=c)
    a.text(v+(.28 if v>0 else -.28),j,('+' if v>0 else '')+fmt(v,2)+'%',ha='left' if v>0 else 'right',va='center',weight='bold',color=c)
note(.211,'Для основного TWIG сохраняем прежний решатель',
     'Преобразование ошибки через условную функцию распределения немного улучшило три записи.\nНа летнем FoMo APE выросла с 0,216 до 0,246 м. Геометрическое среднее отношений выросло\nна 2,65%. Здесь повторили CPU-часть на сохранённых выходах графа. Независимой проверки\nна новых маршрутах нет.')
finish()
pdf.close()
