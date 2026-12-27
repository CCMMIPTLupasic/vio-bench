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
from distribution import routes
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
from scipy import stats as ss
pdf=PdfPages('TWIG-distributions.pdf')
data=dict(np.load('pairs.npz'))
valid=data['fb']<.5
spot=np.isin(data['route'],['spot_hard','spot_easy'])
groups=[('car','Автомобиль',valid&~spot),('spot','Робот Spot',valid&spot)]
colors=[B,O,G]
names=['CoTracker3','KLT','Средняя координата']
def panel(x,y,w,h,cap):
    a=ax(x,y,w,h)
    a.set_title(cap,fontsize=10.6,pad=12)
    return a
def key(y):
    for x,c,s in zip([.165,.407,.556],colors,names):tx(x,y,'━  '+s,c,10,True)
def cdf(a,x,maxval,c):
    v=np.sort(abs(x));a.plot(v,np.arange(1,len(v)+1)*100/len(v),lw=1.65,color=c);a.set_xlim(0,maxval);a.set_ylim(0,101)
def pick(file,**kw):
    return [r for r in read(file)if all(r[k]==v for k,v in kw.items())]
def label(a,x,y):
    a.set_xlabel(x);a.set_ylabel(y)
start('РАСПРЕДЕЛЕНИЕ ОШИБОК','Насколько близки две оценки точки','Для каждого исходного пикселя взяли предсказания KLT и CoTracker3 в одном целевом кадре.\nСовместная оценка — середина отрезка между ними. Все расстояния указаны в пикселях.')
metric(.062,.796,'80 417','пар после проверки KLT')
metric(.397,.796,'0,75 пикс.','медиана расхождения',B)
metric(.71,.796,'4,92 пикс.','95-й процентиль',O)
a=panel(.12,.463,.81,.207,'Расстояние между предсказаниями KLT и CoTracker3')
edges=np.linspace(0,2.4,121)
for name,q,c in [('До проверки',np.isfinite(data['lk']),S),('После проверки',valid,G)]:
    d=data['d'][q];edges=np.geomspace(.01,200,101)
    a.stairs(np.histogram(d,edges)[0]*100/len(d),edges,color=c,lw=1.8,label=name)
a.set_xscale('log');a.set_xticks([.01,.03,.1,.3,1,3,10,30,100],['0,01','0,03','0,1','0,3','1','3','10','30','100'])
a.set_xlim(.01,200);a.set_ylim(bottom=0);a.legend(frameon=False,loc='upper right')
label(a,'Расстояние, логарифмическая шкала','Доля в интервале, %')
note(.378,'Что отсеивает обратная проверка','Из 127 620 видимых наблюдений CoTracker3 у 116 143 нашлась координата KLT. До проверки\n95 % пар расходились не более чем на 74,31 пикселя. После проверки 95 % уложились в 4,92.\nНа каждом шаге KLT должен вернуться в предыдущий кадр с ошибкой меньше 0,5 пикселя.')
note(.239,'Что именно измеряем','Расхождение — длина вектора между двумя предсказаниями. Отклонение каждого от середины\nравно половине этой длины. Для оценки ошибки самой середины нужен внешний ориентир.\nПо эталонным позам можно проверить расстояние до эпиполярной линии. На части точек\nлидар даёт и приближённую двумерную координату.')
tx(.062,.093,'Шесть фрагментов M3ED по 9,96 с, 16 324 исходные точки. Один трек может дать несколько пар.',S,9)
finish()
start('ПОПЕРЕЧНАЯ ОШИБКА','Как часто ошибка выходит за допуск','На графиках показана доля наблюдений, у которых абсолютное расстояние до эпиполярной\nлинии укладывается в заданный допуск. Чем выше кривая, тем больше точек проходит проверку.')
key(.798)
for j,(n,h,q)in enumerate(groups):
    a=panel(.119+.454*j,.479,.355,.235,h+'    ·    '+f'{q.sum():,}'.replace(',',' ')+' пар')
    for fld,c in zip(['co','lk','avg'],colors):cdf(a,data[fld][q],5 if not j else 20,c)
    label(a,'Допуск, пикс.','Доля в допуске, %' if not j else '')
note(.395,'Усреднение помогает в основном на автомобиле','На автомобильных записях средняя абсолютная ошибка CoTracker3 составила 0,775 пикселя,\nKLT — 0,794, их середины — 0,718. Доля ошибок больше 2 пикселей у середины снизилась\nдо 5,6 % с 6,8 % у CoTracker3. На Spot она почти не изменилась и осталась около 57 %.')
note(.255,'Вся выборка после проверки KLT','Медианы абсолютной ошибки у CoTracker3, KLT и средней координаты равны 0,827, 0,824\nи 0,775 пикселя. На 95-м процентиле значения почти совпадают — 6,35, 6,45 и 6,35.\nОбъединение улучшает типичный результат, но крупные отклонения остаются.')
note(.135,'Как читать различия','У каждой пары одинаковый вес. Вклад поездок зависит от числа точек. Ошибка вдоль линии\nздесь не измеряется. Проверка с лидаром приведена на странице 5.')
finish()
start('СОВМЕСТНОЕ РАСПРЕДЕЛЕНИЕ','Когда два трекера согласны и ошибаются','На обеих осях отложена знаковая поперечная ошибка. На диагонали два предсказания\nсовпадают по этой координате. Чем темнее область, тем больше в ней пар.')
for j,(n,h,q)in enumerate(groups):
    rho=float(pick('dependence',route=n,sample='pass')[0]['spearman'])
    a=panel(.119+.46*j,.515,.327,.26,h+'    ·    ρ = '+fmt(rho))
    a.grid(False)
    x,y=data['co'][q],data['lk'][q]
    a.hist2d(x,y,bins=95,range=[[-8,8],[-8,8]],norm=LogNorm(vmin=1,vmax=1400),cmap='Blues')
    a.plot([-8,8],[-8,8],ls='--',color=O,alpha=.85,lw=.8)
    a.set_aspect('equal');a.set_xticks([-8,-4,0,4,8]);a.set_yticks([-8,-4,0,4,8])
    label(a,'CoTracker3, пикс.','KLT, пикс.')
tx(.062,.447,'Показана область ±8 пикселей. Коэффициент Спирмена ρ рассчитан по всем парам каждой группы.',S,9)
note(.399,'Расхождение как сигнал риска','На автомобиле при расстоянии между прогнозами меньше 1 пикселя средняя координата\nошиблась поперёк линии больше чем на 2 пикселя в 2,1 % случаев. При расхождении от 3 пикселей\nэта доля выросла до 17,3 %. На Spot соответствующие доли составили 54,7 и 67,8 %.')
a=panel(.12,.127,.80,.144,'Вероятность поперечной ошибки средней координаты больше 2 пикселей')
for j,(n,h,_)in enumerate(groups):
    rows=pick('gap_bins',route=n,sample='pass')[:7]
    a.plot(np.arange(7),100*arr(rows,'avg2'),marker='o',ms=4,color=[B,O][j],label=h,lw=1.6)
a.set_ylim(0,85);a.legend(loc='center left',ncol=2,frameon=False)
a.set_xticks(range(7),['< 0,5','0,5–1','1–2','2–3','3–5','5–10','≥ 10'])
label(a,'Расстояние между предсказаниями, пикс.','Доля, %')
finish()
start('МОДЕЛЬ РАСПРЕДЕЛЕНИЯ','Какую форму имеют хвосты','Подобрали параметры по первым кадрам каждой записи и проверили на последних. Входные окна\nмежду частями не пересекаются. Сравнение описывает эти шесть отрезков.')
for j,(name,field,title)in enumerate([('ponds','co','Ponds Short   /   CoTracker3'),('m3ed','lk','Tree Tunnel   /   KLT')]):
    a=panel(.117+.46*j,.518,.35,.226,title)
    q=valid&(data['s']>=51)&(data['route']==name)
    vals=data[field][q];edges=np.linspace(-6,6,49)
    hist=np.histogram(vals,edges)[0]/(.25*len(vals))
    a.scatter(.5*(edges[1:]+edges[:-1]),np.where(hist>0,hist,np.nan),c=N,s=9,zorder=4)
    for model,c in [('norm',S),('laplace',O),('t',G)]:
        row=pick('fits',route=name,field=field,model=model)[0]
        pars=[float(row['loc']),float(row['scale'])]
        if model=='t':pars=[float(row['shape'])]+pars
        xx=np.linspace(-6,6,300);a.plot(xx,getattr(ss,model).pdf(xx,*pars),color=c,lw=1.45)
    a.set_yscale('log');a.set_xlim(-6,6);a.set_ylim(.0003,1.1);label(a,'Знаковая ошибка, пикс.','Плотность, 1/пикс.'if not j else '')
for x,c,s in [(.09,N,'●  Наблюдения'),(.295,S,'━  Нормальное'),(.516,O,'━  Лапласа'),(.714,G,'━  Стьюдента')]:tx(x,.808,s,c,9.7,True)
note(.445,'Для ошибки каждого трекера','По правдоподобию на отложенных кадрах распределение Стьюдента выиграло на четырёх\nотрезках из шести, Лапласа — на двух. Так получилось для каждого трекера и средней точки.\nУ CoTracker3 разница между двумя лидерами в среднем мала. Нормальное не выиграло ни разу.')
note(.306,'Для расхождения между трекерами','Для знаковых компонент разности вдоль и поперёк линии на всех шести записях выиграло\nраспределение Стьюдента. Для длины этого вектора на всех шести выиграло логнормальное\nраспределение по сравнению с гамма-распределением и распределением Вейбулла.')
note(.167,'Что можно использовать в модели','Отдельно оценивать общий сдвиг двух трекеров и их расхождение. Расхождение наблюдаемо\nбез эталона, но по нему нельзя восстановить общий сдвиг. Оценивать его придётся через\nдополнительные измерения или согласованность движения между кадрами.')
finish()
start('ПРОВЕРКА ПО ГЛУБИНЕ','Что меняет внешний ориентир','Для 7 246 пар удалось получить глубину из однородной окрестности на карте лидара M3ED.\nСравнили двумерное расстояние до проекции этой точки в целевой кадр.')
key(.80)
for j,(n,h,_)in enumerate(groups):
    a=panel(.118+.455*j,.555,.35,.18,h)
    q=valid&data['ld']&(spot if j else ~spot)
    for fld,c in zip(['co_epe','lk_epe','avg_epe'],colors):cdf(a,data[fld][q],20,c)
    label(a,'Расстояние до проекции, пикс.','Доля в допуске, %'if not j else '')
note(.477,'Двумерная ошибка средней точки','Медиана расстояния до проекции лидара составила 2,62 пикселя против 2,76 у CoTracker3\nи 2,64 у KLT. 95-й процентиль — 13,90, 14,08 и 14,40 пикселя соответственно. На результаты\nвлияют привязка к поверхности, синхронизация, калибровка и эталонное движение камеры.')
note(.332,'Почему осторожно с выводами по Spot','Проверили другую интерполяцию поворота. Между эталонными позами учли показания\nгироскопа, сохранив исходные ориентации в узлах. Средняя поперечная ошибка CoTracker3\nна Spot Easy снизилась с 2,47 до 1,28 пикселя, на Spot Hard — с 4,78 до 2,46. Предсказания\nтрекера не менялись. Часть наблюдаемого отклонения зависит от построения эталона.')
note(.176,'Как это связано с навигацией','При успешной проверке KLT брали середину двух предсказаний, иначе оставляли CoTracker3.\nВ диагностическом графе APE уменьшилась на пяти из шести отрезков. Вариант с заменой\nкоординаты на KLT был точнее середины на пяти. Результаты полного TWIG пока неизвестны.')
tx(.062,.083,'Данные и глубина M3ED',B,8.5,url='https://m3ed.io/download/')
tx(.94,.083,'Проекция лидара в коде авторов',B,8.5,ha='right',url='https://github.com/daniilidis-group/m3ed/blob/main/build_system/lidar_depth/fasterlio_gt.py')
finish()
start('ПО МАРШРУТАМ','Можно ли найти плохой трек внутри кадра','Сравнили две точки с одними и теми же начальным и конечным кадрами. У одной ошибка\nсредней координаты поперёк линии больше 2 пикселей, у другой — в пределах 2 пикселей.')
a=panel(.21,.56,.67,.193,'Как часто у худшей точки трекеры расходятся сильнее')
q=pick('within',field='avg')
y=np.arange(6)
v=100*arr(q,'within')
a.barh(y,v,height=.57,color=[B]*4+[G]*2)
a.set_yticks(y,list(routes.values()));a.invert_yaxis()
a.axvline(50,color=N,ls='--',lw=1)
a.set_xlim(0,100);a.grid(axis='y',visible=False)
for yy,vv in enumerate(v):a.text(vv+1,yy,fmt(vv,1)+' %',va='center',weight='bold')
a.set_xlabel('Доля верных сравнений, %    /    пунктир — случайный выбор')
note(.495,'Что остаётся при одинаковом движении камеры','На Tree Tunnel по расхождению удаётся выбрать худшую из двух точек в 79,6 % сравнений.\nНа Sand — в 62,2 %, на обоих фрагментах Spot — примерно в 55 %. Учтены все сравнения\nвнутри пары кадров. При равном расхождении засчитывали половину балла.')
a=panel(.21,.19,.67,.151,'Расстояние между KLT и CoTracker3, пикс.')
for yy,n in enumerate(routes):
    r=pick('distribution',route=n,sample='pass',field='d')[0]
    x1,x2=[float(r[k])for k in ('q50','q95')]
    c=B if yy<4 else G
    a.plot([x1,x2],[yy,yy],color=c,lw=2,marker='o',ms=5)
    a.text(x1-.13,yy,fmt(x1),ha='right',va='center');a.text(x2+.13,yy,fmt(x2),va='center')
a.set_yticks(y,list(routes.values()));a.invert_yaxis();a.set_ylim(5.5,-.5)
a.set_xlim(-.15,7.3);a.grid(axis='y',visible=False)
a.set_xlabel('Слева — медиана, справа — 95-й процентиль')
tx(.062,.12,'На Spot трекеры ближе друг к другу, хотя поперечная ошибка относительно эталона выше.\nЕдиный порог расхождения для двух платформ по этим данным обосновать нельзя.',N,10.5)
finish()
pdf.close()
