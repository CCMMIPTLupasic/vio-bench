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
pdf=PdfPages('TWIG-neighbors.pdf')
from stencil import sample,OFF
import cv2
import matplotlib.patheffects as pe
start('ЛОКАЛЬНАЯ ПРОВЕРКА ТРЕКА','Когда трек возвращается, но промахивается',
      'Grove3 из Middlebury. Для этой пары изображений известно истинное смещение пикселей.\nВыбран пример, в котором обычная проверка вперёд-назад пропускает ошибку.')
r=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
h=r[(r['scene']=='Grove3')&(r['x']==390)&(r['y']==312)][0]
x=np.array([h['x'],h['y']]);y=np.array([h['vx'],h['vy']]);gt=np.array([h['gx'],h['gy']])
a,b=[cv2.imread('inputs/Grove3'+str(j)+'.png',0)for j in (0,1)]
s=sample(a,b,np.array([[0,1,*x,*y]]))[0]
back=x+s[:10].reshape(-1,2)+OFF
light='#63f7dc';orange='#ff814b';yellow='#ffdc49'
def marker(g,p,m,color,sz):
    g.scatter(*p,s=sz,marker=m,facecolors='none' if m=='o' else color,edgecolors=color if m=='o' else None,linewidths=2,zorder=6,path_effects=[pe.withStroke(linewidth=4,foreground='#123047')])
for j,(im,pt,tit) in enumerate([(a,x,'1    Исходный кадр'),(b,y,'2    Следующий кадр')]):
    g=ax(.062+.454*j,.461,.422,.319)
    g.grid(False);g.imshow(im,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    g.set(xlim=(pt[0]-22,pt[0]+22),ylim=(pt[1]+21,pt[1]-21),xticks=[],yticks=[])
    g.set_title(tit,fontsize=11,pad=7)
    if j:
        g.plot([gt[0],y[0]],[gt[1],y[1]],color='white',lw=1.7)
        marker(g,gt,'+',light,135);marker(g,y,'o',orange,110)
        for q in OFF[1:]+y:marker(g,q,'o',yellow,65)
    else:
        for q in back[1:]:marker(g,q,'o',yellow,65)
        marker(g,x,'+',light,130)
        mid=back[1:].mean(0)
        marker(g,mid,'o',orange,80)
tx(.064,.446,'Крест — исходная точка. Оранжевый круг —\nцентр вернувшихся соседей.',S,9.7)
tx(.518,.446,'Крест — эталон. Оранжевый круг — результат\nKLT. Жёлтым показаны четыре соседа.',S,9.7)
metric(.062,.358,'0,026 пикс.','ошибка возврата центра',B)
metric(.395,.358,'6,17 пикс.','промах относительно эталона',O)
metric(.748,.358,'2,70 пикс.','расхождение с соседями',G)
note(.252,'Как проверяем',
     'Вокруг найденной точки берём по две точки на расстоянии 12 пикселей по горизонтали\nи вертикали. Каждую независимо ведём назад и проверяем повторным проходом вперёд.\nЕсли обе точки пары вернулись в пределах 0,5 пикселя, их середина даёт прогноз центра.')
tx(.062,.116,'Для локально линейного преобразования симметричная пара переносит центр точно. На границе\nобъектов возможны разные движения даже в статичной сцене. Расхождение служит признаком риска.',S,9.6)
finish()
start('ПРОВЕРКА БЕЗ ОБУЧЕНИЯ НА ТЕСТОВОЙ ЗАПИСИ','Что добавляют соседние точки',
      'Модель обучалась на двух лесных записях M3ED и проверялась на третьей. Все треки уже прошли\nштатную проверку KLT. В каждом кадре отмечали 10% наиболее подозрительных соответствий.')
tx(.062,.79,'Доля выявленных геометрических ошибок, %',N,13,True)
tx(.062,.746,'■  Только центр',S,10,True);tx(.355,.746,'■  + Успех возврата соседей',B,10,True);tx(.728,.746,'■  + Расхождение',G,10,True)
labs=['Tree Tunnel','Ponds Short','Sand 1'];ns=['m3ed','ponds','sand']
v=read('heldout')
g=ax(.235,.489,.68,.212)
g.set(xticks=[],yticks=range(3),yticklabels=labs,ylim=(2.47,-.47),xlim=(0,43))
for j,n in enumerate(ns):
    for k,color in enumerate([S,B,G]):
        value=100*float([r for r in v if r['route']==n][k]['recall'])
        g.barh(j+(k-1)*.25,value,height=.21,color=color)
        g.text(value+.55,j+(k-1)*.25,fmt(value,1),va='center',color=color,weight='bold',size=9)
tx(.062,.464,'Критерий — расстояние свыше 1 пикселя от линии, допустимой по эталонному движению камеры.\nТакой тест пропускает ошибки вдоль линии и чувствителен к точности эталона и синхронизации.',S,9.7)
note(.382,'Полезно уже знать, сколько соседей вернулось',
     'На Tree Tunnel при двух успешных парах доля ошибок составила 3,0%, при одной — 8,5%,\nпри потере обеих — 22,7%. На этой записи сам факт возврата почти полностью объясняет\nприрост. На Ponds и Sand дополнительную пользу даёт величина расхождения.')
note(.252,'На точной разметке оптического потока результат неоднозначный',
     'В Grove2 из 46 промахов больше 1 пикселя модель центра выявила 26, с соседями — 22.\nВ Grove3 из 147 промахов выявлено 40 и 38 соответственно. Это две пары изображений.\nПоказательный пример с первой страницы не описывает все треки.')
tx(.062,.107,'В модель центра входят ошибка возврата, фотометрическая ошибка и длина трека в пикселях.\nВо всех трёх вариантах использована логистическая регрессия.',S,9.5)
finish()
start('ВЛИЯНИЕ НА ТРАЕКТОРИЮ','На Tree Tunnel ошибка снизилась на 2,6%',
      'Вес трека в расчёте масштаба и движения уменьшается при расхождении с соседями.\nНа Tree Tunnel повторили CPU-часть TWIG с сохранённым выходом SuperPoint, CoTracker3 и графа.')
tx(.062,.79,'TWIG на Tree Tunnel • APE RMSE, м',N,13,True)
g=ax(.345,.552,.556,.188)
rows=read('results')
def value(m,n='m3ed',c='twig'):
    return float(next(r['ape']for r in rows if r['branch']==c and r['route']==n and r['model']==m))
g.set(yticks=range(4),yticklabels=['Штатный TWIG','Вес по возврату центра','Одна пара соседей','Две пары соседей'],ylim=(3.5,-.5),xlim=(1.244,1.3),xticks=[1.25,1.26,1.27,1.28,1.29])
g.grid(axis='y',visible=False)
sh=np.array([value('shuffle'+str(i))for i in range(30)])
g.axvspan(min(sh),max(sh),color=L,alpha=.72)
for j,m in enumerate(['base','fb','pair','four']):
    val=value(m);color=G if j==3 else S if not j else B
    g.scatter(val,j,c=color,s=50,zorder=3)
    g.text(val+.0015,j,fmt(val,4),va='center',color=N,weight='bold',size=9)
tx(.062,.496,'Серая область — диапазон APE в 30 опытах со случайной перестановкой тех же весов внутри\nкаждого направления пары кадров. Минимум составил 1,2573 м, медиана — 1,2690 м.',S,9.6)
note(.411,'Выигрыш 2,6% пока подтверждён только на одной записи',
     'В отдельной ветке KLT без нейросетевого графа две пары увеличили APE на 2,36% на Tree Tunnel,\nна 0,94% на Ponds и на 0,16% на Sand. Проверка готовыми обратными треками отличается\nот запуска четырёх соседей. На четырёх записях TWIG она помогла только на летнем FoMo.')
note(.282,'Дополнительная вычислительная нагрузка',
     'Медиана на CPU arm64 с одним потоком OpenCV для двух соседей — 1,80 мс, для четырёх —\n3,04 мс на одно направление пары кадров. Измерены только два прохода KLT на 98 парах\nTree Tunnel, без чтения кадров. Время работы TWIG целиком с этим изменением не измерялось.')
tx(.062,.146,'При отсутствии успешных пар оставляли исходный вес. Для остальных треков множитель равен\n1 / (1 + (r / 0,7)²), где r — расхождение в пикселях. Веса нормировали внутри набора опор.\nПараметры основной версии TWIG сохранены.',S,9.6)
finish()
pdf.close()
