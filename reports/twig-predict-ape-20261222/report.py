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
from local import names
pdf=PdfPages('TWIG-predict-APE.pdf')
rows=read('all_ape')
def gain(r,ref,new):return 100*(1-float(r[new])/float(r[ref]))
def panel(x,y,w,h,cap):
    a=ax(x,y,w,h);a.set_title(cap,fontsize=10.4,pad=10)
    return a
start('ГЛУБИНА И ТРЕКИНГ','Что помогает уменьшить ошибку траектории','По четыре фрагмента с каждой из шести записей M3ED. База — KLT с весом по возрасту\nи фиксированной стереоглубиной. Ошибка APE измеряется в метрах без подгонки масштаба.')
metric(.06,.791,'34,1 %','общая глубина трека',G)
metric(.395,.791,'1,65 %','добавили соседей',B)
metric(.718,.791,'35,8 %','вместе против базы',G)
tx(.062,.703,'Медианное снижение APE на 16 автомобильных отрезках. Второе число отсчитывается от первого варианта.',S,9)
a=panel(.207,.398,.699,.224,'Изменение APE от совместной оценки движения и глубины')
for y,(n,title) in enumerate(names.items()):
    part=[r for r in rows if r['route']==n]
    val=[gain(r,'age','shared')for r in part]
    for j,(r,v) in enumerate(zip(part,val)):
        a.barh(y+(j-1.5)*.19,v,.158,color=G if v>=0 else O,alpha=1 if r['poses']=='84' else .43)
a.set_yticks(range(6),list(names.values()));a.invert_yaxis();a.set_xlim(-45,55)
a.axvline(0,c=N,lw=1);a.grid(axis='y',visible=False);a.set_xlabel('Снижение APE, %     /     правее нуля лучше')
tx(.062,.331,'По четыре столбца сверху вниз в порядке серий 1–4. Бледный цвет отмечает неполное покрытие поз.',S,9.3)
note(.285,'Автомобиль','Общая глубина уменьшила APE на всех 16 отрезках. На 13 отрезках со всеми 84 позами\nмедиана выигрыша составила 34,5 %. На фрагментах Tree Tunnel дополнительная поправка\nпо соседям помогла во всех четырёх случаях.')
note(.149,'Робот Spot','На четырёх полных отрезках Spot совместная оценка глубины выиграла дважды. На одном\nиз отрезков Spot Easy APE выросла с 3,28 до 4,57 см. Устойчивого выигрыша здесь нет.')
finish()
start('МЕХАНИЗМ','Как прогноз попадает в оптимизацию','KLT продолжает вести исходную точку. Решатель отдельно учитывает прогноз смещения\nи уточняет единственную глубину этой точки в кадре рождения.')
note(.789,'1    Измеряем ошибку на предыдущем шаге','В кадре рождения берём до 16 соседних точек SuperPoint в радиусе 60 пикселей. По их трекам,\nглубине и повороту от гироскопа строим эпиполярную линию для центра. Целевую координату\nцентра исключаем из построения. Расстояние до линии сохраняем со знаком.')
tx(.145,.659,r'$e_{i,t-1} = n_{i,t-1}^{\mathsf{T}}(u_{i,t-1}-b_{i,t-1})$',B,16)
tx(.062,.612,'Здесь u — координата KLT, b — проекция после поворота камеры, n — единичная нормаль к линии.',S,9)
note(.553,'2    Переносим поперечную ошибку на один шаг','Гироскоп задаёт поворот между кадрами. Переносим направление нормали с этим поворотом\nи сохраняем величину ошибки. При отсутствии предыдущей оценки поправка равна нулю.')
tx(.145,.447,r'$\widetilde u_{i,t}=u_{i,t}-e_{i,t-1}\,\widehat n_{i,t}$',B,16)
tx(.062,.396,'Поправка действует только в измерении графа. Содержимое буфера KLT остаётся прежним.',S,9)
note(.339,'3    Уточняем движение камеры и диспаратность каждой точки','Одно измерение стереопары в момент рождения даёт начальную диспаратность. Все следующие\nнаблюдения этой же точки вместе уточняют её. Штраф за отклонение от стереопары входит один раз.')
tx(.102,.227,r'$\min_{p,d}\quad\sum_{i,t} w_{t-s_i}\,\log(1+\|r_{it}(p,d_i,\widetilde u_{it})\|^2)+\sum_i \left(\frac{d_i-d_i^0}{0.5}\right)^2$',B,15)
tx(.062,.143,'p — центры камер, d — диспаратность в пикселях, w — вес по возрасту трека. Визуальная невязка r\nнормирована на 1 пиксель. Масштаб априорного отклонения 0,5 пикселя — допущение эксперимента.',N,10)
finish()
start('КОНТРОЛЬНЫЕ ПРОВЕРКИ','Какой вклад дают локальные треки','На графике меняется только способ применения прогноза при общей глубине трека.\nКаждая точка обозначает один отрезок, вертикальная черта — медиану по автомобилю.')
a=panel(.321,.55,.585,.215,'Добавочное снижение APE, %')
for j,(key,label)in enumerate([('shared_shift','Поправка со знаком'),('shared_lag','Снижение веса'),('shuffled','Перемешали поправки'),('reversed','Поменяли знак')]):
    v=np.sort([gain(r,'shared',key)for r in rows if r['platform']=='car'])
    c=[G,B,S,O][j]
    a.scatter(v,j+np.linspace(-.19,.19,len(v)),c=c,s=19,alpha=.72)
    a.plot([np.median(v)]*2,[j-.32,j+.32],c=N,lw=2.2)
a.set_yticks(range(4),['Поправка со знаком','Снижение веса','Перемешали поправки','Поменяли знак'])
a.set_ylim(3.55,-.55);a.axvline(0,c=S,ls='--',lw=.8);a.grid(axis='y',visible=False)
a.set_xlabel('Изменение относительно общей глубины без поправки, %')
note(.476,'Сравнение на автомобиле','Поправка со знаком помогла на 12 из 16 отрезков. При перемешивании значений между точками\nодной пары кадров медианный выигрыш снизился с 1,65 до 0,39 %. При смене знака медианная\nошибка выросла на 0,64 %. Одна перестановка служит диагностикой, статистический вывод ограничен.')
note(.334,'Что получилось на Tree Tunnel','Во второй серии APE составила 1,235 м с фиксированной глубиной, 0,618 м с общей глубиной\nи 0,607 м с поправкой по соседям. В четвёртой серии — 0,913, 0,609 и 0,599 м соответственно.\nВсе четыре фрагмента этого маршрута содержат по 84 оценённые позы.')
note(.193,'Границы проверки','Все варианты сравнивались на одинаковых позах внутри каждого фрагмента длиной 9,96 с.\nВ 17 из 24 случаев граф охватил весь отрезок, в остальных — от 42 до 74 поз. Это исследовательский\nграф с фиксированной ориентацией по гироскопу. Перенос на полные маршруты и в TWIG с оценкой\nсмещения гироскопа требует отдельного прогона.')
finish()
pdf.close()
