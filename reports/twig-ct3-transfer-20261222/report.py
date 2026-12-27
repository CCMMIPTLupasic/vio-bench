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
    tx(.062,.044,'Статичные сцены за городом     /     M3ED    ·    6 лесных записей',S,8.5)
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
from evaluate import clips
pdf=PdfPages('TWIG-transfer.pdf')
routes=dict(sand='Sand',ponds='Ponds Short',long='Ponds Long',m3ed='Tree Tunnel',spot_easy='Spot Easy',spot_hard='Spot Hard')
data=read('results')+read('alternative')
def vals(method,k='ape'):
    return np.array([float(next(r[k]for r in data if r['method']==method and r['rotation']=='gyro'and r['route']==n))for n in clips])
def gain(m):
    return 100*(1-vals(m)/vals('first'))
def compare(a,keys,lab,cols):
    y=np.arange(6)
    for i,(m,label,c)in enumerate(zip(keys,lab,cols)):
        off=(i-.5)*.33
        v=gain(m)
        a.barh(y+off,v,.3,label=label,color=c)
        for j,k in enumerate(v):a.annotate(fmt(k,1)+' %',(k,j+off),xytext=((5 if k>=0 else -5),0),textcoords='offset points',ha='left' if k>=0 else 'right',va='center',color=c,weight='bold',size=9)
    a.set_yticks(y,list(routes.values()));a.invert_yaxis();a.axvline(0,color=N,lw=1)
    a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=8)
    a.set_axisbelow(True);a.grid(axis='x',color=L)
    a.margins(x=.23);a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False)
    a.set_xlabel('Изменение APE относительно первой версии CT3, %      •      правее нуля лучше')
start('ПРОВЕРКА ПЕРЕНОСА','Что даёт независимая проверка трека','Взяли новые фрагменты шести лесных записей. Сравнили два способа использовать KLT,\nкоторый ведёт точку по соседним кадрам и проверяет её возврат на каждом шаге.')
compare(ax(.207,.426,.71,.333),['guard','klt_else_first'],['Отбор с сохранением связности','Замена координаты при успехе'],[O,G])
note(.348,'Замена помогла на четырёх отрезках, отбор — на одном','Оба варианта стартуют с первой видимой версии CoTracker3 (CT3). При отборе убираем\nнепрошедшие наблюдения, кроме необходимых для связи кадров. При замене берём координату\nKLT, если ошибка возврата меньше 0,5 пикселя на каждом шаге. При отказе оставляем CT3.')
note(.212,'Границы результата','На каждой записи использовали 84 кадра за 9,96 с. Это общий граф переносов с фиксированным\nвращением из гироскопа и стереоглубиной в исходном кадре. Выравнивание SE(3) сохраняет\nмасштаб. Вариант замены добавили после анализа Sand и Ponds. Нужна проверка на длинных\nмаршрутах в полном TWIG с совместной оценкой вращения, глубины и смещения гироскопа.')
finish()
start('СЦЕНЫ И НАБЛЮДЕНИЯ','Какие точки отсеивает KLT','На кадрах — середина каждого фрагмента. Внизу показана медиана ожидаемого смещения\nточки из-за переноса камеры после компенсации поворота.')
for j,n in enumerate(clips):
    x=.062+.299*(j%3);y=.657-.164*(j//3)
    a=ax(x,y,.278,.139);a.imshow(plt.imread('inputs/'+n+'.png'),cmap='gray',vmin=0,vmax=1);a.axis('off')
    tx(x+.139,y-.003,routes[n]+'    ·    '+fmt(vals('first','ref')[j],1)+' м',N,9.3,True,ha='center')
a=ax(.11,.24,.822,.165)
q=read('diagnose')
for j,(group,c,label) in enumerate([('pass',G,'Прошли'),('reject',O,'Не прошли')]):
    v=[float(next(z['med_par']for z in q if z['route']==n and z['tracker']=='first'and z['group']==group))for n in clips]
    xx=np.arange(6)+(j-.5)*.39
    a.bar(xx,v,width=.36,color=c,label=label)
    for x,k in zip(xx,v):a.text(x,k+1,fmt(k,1),ha='center',color=c,size=8.5,weight='bold')
a.set_ylim(0,a.get_ylim()[1]*1.18);a.set_axisbelow(True);a.grid(axis='y',color=L);a.legend(loc='lower center',bbox_to_anchor=(.5,.987),ncol=2,frameon=False)
a.set_xticks(range(6),list(routes.values()),fontsize=8.5);a.set_ylabel('Параллакс, пикс.')
note(.184,'Почему отсев может навредить','Крупный параллакс помогает оценить длину шага. При удалении таких точек одновременно\nменяются качество и геометрия наблюдений. В расчёте использованы эталонные позы и глубина\nиз стереопары. Параллакс служит для анализа и не подаётся на вход фильтра.')
finish()
start('АБСОЛЮТНЫЕ ОШИБКИ','Как меняется траектория','Слева ошибка позиции в метрах после жёсткого совмещения. Справа ошибка после разрешения\nодной общей поправки масштаба. В каждой паре сравниваем одни и те же кадры.')
for j,(field,title)in enumerate([('ape','APE, м    /    масштаб фиксирован'),('sim3','APE, м    /    масштаб свободен')]):
    a=ax(.151+.457*j,.452,.324,.305);a.set_title(title,fontsize=10,color=N,weight='bold',pad=12)
    for k,(method,c)in enumerate([('first',B),('klt_else_first',G)]):
        v=vals(method,field);yy=np.arange(6)+(k-.5)*.32
        a.barh(yy,v,.3,color=c)
        for z,y in zip(v,yy):a.annotate(fmt(z,3),(z,y),xytext=(3,0),textcoords='offset points',va='center',color=c,size=8)
    a.set_yticks(range(6),list(routes.values()),fontsize=8);a.invert_yaxis();a.margins(x=.24);a.set_axisbelow(True);a.grid(axis='x',color=L)
tx(.277,.805,'■   Первая версия CT3',B,10,True);tx(.55,.805,'■   Замена при успехе KLT',G,10,True)
note(.385,'Почему нельзя сравнивать обрезанные маршруты','При допуске 0,5 пикселя в крупнейшем связном фрагменте на Sand осталось 74 из 84 поз,\nна Spot Hard — 68 из 84. Возврат необходимых связей восстановил все позы, но на Spot Hard\nошибка при отборе выросла с 12,88 до 20,72 см. Замена сохранила все позы без восстановления.')
note(.25,'Что зафиксировано','Окно из 10 кадров, сдвиг на два кадра, до 100 точек SuperPoint на исходном кадре и четыре\nитерации CoTracker3. Диспаратность скорректирована на +1,5 пикселя для автомобиля. Для Spot\nс другим комплектом камер применена нулевая поправка. Внутри записи калибровка одинакова.')
tx(.06,.112,'В архиве сохранены прогнозы по каждому окну, метрики, контрольные выборки и экспериментальный патч.',S,9)
finish()
pdf.close()
