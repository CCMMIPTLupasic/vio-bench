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
def one(rows,**filters):
    return next(r for r in rows if all(r[k]==v for k,v in filters.items()))
cases=[('m3ed','twig'),('m3ed','klt'),('ponds','klt'),('sand','klt')]
names=['Tree Tunnel · TWIG','Tree Tunnel · KLT','Ponds · KLT','Sand · KLT']
start('ОБРАТНЫЙ ТРЕКИНГ','Что исправляют соседи точки',
      'На лесных записях M3ED локальная поправка уменьшает геометрическую ошибку отдельных\nточек. Чтобы понять влияние на навигацию, разделим эту ошибку на две части.')
metric(.062,.790,'−8,30%','Локальный остаток')
metric(.37,.790,'−0,37%','Связано с движением',B)
metric(.70,.790,'+0,002%','APE на Tree Tunnel',S)
tx(.062,.685,'Снижение среднеквадратичной ошибки, %',N,13,True)
tx(.062,.648,'■  Локальный остаток',G,10,True)
tx(.388,.648,'■  Часть, объяснимая общим движением камеры',B,10,True)
modes=read('modes')
g=ax(.275,.386,.635,.224)
for j,(mode,color)in enumerate([('rest',G),('pose',B)]):
    yy=np.arange(4)+(j-.5)*.34
    v=[-float(one(modes,route=n,branch=c,mode=mode)['change'])for n,c in cases]
    g.barh(yy,v,color=color,height=.27)
    for a,b in zip(yy,v):g.text(b+.14,a,fmt(b),color=color,size=9,va='center',weight='bold')
g.set(yticks=range(4),yticklabels=names,xlim=(0,13),ylim=(3.55,-.55))
g.grid(axis='y',visible=False)
note(.331,'Откуда берётся разница',
     'Если камера ошиблась в повороте, сразу много точек сместятся по согласованному рисунку.\nНа каждой паре кадров мы выделили такой рисунок для малых поворотов и изменений направления\nдвижения. Остаток показывает, что общей поправкой положения камеры объяснить нельзя.')
note(.211,'На Tree Tunnel локальная часть дала 90% снижения суммы квадратов ошибок',
     'В расчёте 807 пар кадров TWIG с 10 и более опорами. При минимуме 20 опор доля составила 93%.\nРасчёт использует эталонное движение и линейное приближение. Реальный решатель учитывает\nтакже глубину, гироскоп и веса точек. В ветках KLT своя начальная траектория без графа TWIG.')
tx(.062,.093,'APE — среднеквадратичная ошибка положения после совмещения без изменения масштаба.',S,9)
finish()

start('МОДЕЛЬ ОШИБКИ','Как определить направление поправки',
      'Tree Tunnel, кадры 359 и 360. Выбран удачный пример с двумя полными парами. Кружок отмечает\nцентральную точку, голубые крестики — соседей, которых отслеживаем справа налево.')
z=np.load('example.npz')
d=z['data']
off=np.array([[12,0],[-12,0],[0,12],[0,-12]])
for j,(title,img,x,uv,offset)in enumerate([('359   /   Куда вернулись соседи','before',.062,d[1:3],off+z['back'][1:]),('360   /   Где их выбрали','after',.515,d[3:5],off)]):
    tx(x,.79,title,N,11,True)
    g=ax(x,.545,.425,.21)
    g.imshow(z[img],cmap='gray',vmin=0,vmax=255)
    g.set(xlim=(uv[0]-37,uv[0]+37),ylim=(uv[1]+24,uv[1]-24))
    g.axis('off')
    for col,w in [(N,3.8),('#5CEAFF',2.)]:
        g.scatter(*(uv+offset).T,color=col,marker='+',s=110,lw=w)
        g.scatter(*uv,facecolors='none',edgecolors=N if col==N else '#FFE065',s=85,lw=w)
tx(.062,.517,'Ошибка возврата центра 0,10 пикселя. После поправки расстояние до линии, допустимой при\nэталонном движении камеры, снизилось с 1,29 до 0,79 пикселя. Вдоль линии проверка не работает.',S,9.7)
tx(.062,.445,'Обратное смещение и ограничение его величины',N,12,True)
tx(.062,.40,r'$\Delta u = -\,a\,d\,/\,\sqrt{1+(\Vert d\Vert/b)^2}$',G,16)
tx(.48,.404,'d — смещение середины вернувшихся пар\nот исходной точки. Без полной пары Δu = 0.',N,10)
tx(.062,.334,'Для проверки использовали проекцию Δu поперёк линии. Коэффициенты a и b оценивали\nпо двум другим маршрутам методом максимального правдоподобия. Максимальная величина\nпоправки a·b составила 0,81–0,88 пикселя в зависимости от обучающей пары.',N,10.5)
note(.225,'Где заканчиваются доказательства',
     'Среди 21 972 опор TWIG число отклонений больше пикселя снизилось с 2 264 до 2 102.\nНо в двух парах Middlebury с известным двумерным смещением полная поправка по обеим\nкоординатам увеличила число таких промахов с 46 до 54 и со 147 до 154. Улучшение геометрии\nна M3ED само по себе не подтверждает, что KLT точнее находит физическую точку.')
finish()

start('ПРОВЕРКА ТРАЕКТОРИИ','Где меняется точность TWIG',
      'Tree Tunnel, 993 сопоставленные позы. Повтор на CPU с сохранёнными выходами нейросетевого\nграфа. Во всех вариантах меняли только обработку вспомогательных опор KLT.')
rows=read('pathway')+read('shifted')+read('results')
ms=['base','median','solver','four','post-center-dual','post-full-dual','shift-normal-plain','shift-normal-weighted','shift-xy-plain']
labs=['Исходный TWIG','Вес только в медиане масштаба','Вес только в решателе','Вес в обоих этапах','Модель разброса без соседей','Модель разброса с соседями','Поправка поперёк линии','Поправка и модель разброса','Поправка по двум координатам']
tx(.062,.791,'APE, м   ·   меньше — лучше',N,13,True)
g=ax(.414,.45,.49,.30)
values=[float(one(rows,route='m3ed',config='twig',model=m)['ape'])for m in ms]
g.axvline(values[0],color=S,lw=1,ls='--')
for j,v in enumerate(values):
    col=S if j==0 else G if j<=3 else B
    g.scatter(v,j,s=46,c=col,zorder=4)
    g.text(v+.00145,j,fmt(v,4),color=col,va='center',weight='bold',size=9.4)
g.set(yticks=range(len(labs)),yticklabels=labs,ylim=(len(ms)-.5,-.5),xlim=(1.247,1.31),xticks=[1.25,1.26,1.27,1.28,1.29,1.30])
g.grid(axis='y',visible=False)
note(.399,'Прежний вес сильнее всего влияет на начальный масштаб',
     'Когда соседние треки расходятся с центром, прежний вариант уменьшает вес точки. Взвешенная\nмедиана задаёт начальный масштаб шага. При применении веса на обоих этапах APE падает\nна 2,6%, но 95-й процентиль ошибки растёт с 2,07 до 2,20 м. В трёх контролях KLT APE выросла.')
note(.262,'Что дала вероятностная модель',
     'Разброс поперёк и вдоль линии оценивали отдельно по распределению Стьюдента. Обучение\nна всех точках завышало разброс у отобранных опор Tree Tunnel. Переобучение на опорах двух\nдругих записей улучшило прогноз ошибки, но вклад соседей в APE остался малым.')
tx(.062,.123,'Решение для основной версии',G,11,True)
tx(.062,.095,'Оставить исходные веса. Следующая проверка — согласованная ошибка группы опор в одном кадре.',N,9.8)
finish()
pdf.close()
