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
    tx(.062,.044,'Статичные сцены за городом     /     M3ED Tree Tunnel',S,8.5)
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
pdf=PdfPages('TWIG-depth-tracker.pdf')
def pick(file,**kw):
    return [r for r in read(file)if all(r[k]==v for k,v in kw.items())]
def get(file,col,**kw):
    z=pick(file,**kw);assert len(z)==1
    return float(z[0][col])
def title(a,s):
    a.set_title(s,loc='left',size=11,weight='bold',pad=12);a.set_axisbelow(True);a.grid(axis='y',color=L,lw=.7)
def bars(a,vals,labels,cols):
    a.bar(np.arange(len(vals)),vals,color=cols,width=.65)
    a.set_ylim(0,max(vals)*1.21)
    a.set_xticks(np.arange(len(vals)),labels,fontsize=8.5)
    for j,v in enumerate(vals):a.text(j,v+max(vals)*.032,fmt(v),ha='center',color=cols[j],weight='bold',size=9.4)
def ape(key,group,method,col='ape'):
    return get('replace',col,key=key,group=group,method=method)
segments=[(.111,'pathA','А    /    171,49 м    ·    204 позы'),(.585,'pathB','Б    /    82,05 м    ·    84 позы')]
start('ВЫВОД','Отбор точек уменьшил ошибку масштаба','На двух отрезках одной поездки проверили, возвращается ли точка в исходный пиксель.\nПосле этой проверки в граф передавали первую видимую координату CoTracker3.')
for x,key,label in segments:
    a=ax(x,.56,.343,.193);title(a,label)
    v=[ape(key,g,h)for g,h in [('full','latest'),('full','first'),('matched_fb','first'),('matched_fb','KLT')]]
    bars(a,v,['Последняя','Первая','Первая\nс отбором','KLT\nс отбором'],[S,B,G,O]);a.set_ylabel('APE RMSE, м')
note(.476,'Сколько даёт сам отбор','Сравнение с первой версией без отбора даёт снижение APE на 10,0 % на А и на 18,7 % на Б.\nЧисло поз сохранилось. Заменив координаты на KLT после отбора, получили ещё 41 см\nвыигрыша на А и 3 см ухудшения на Б. Преимущество KLT зависит от участка.')
note(.34,'Что изменилось на траектории','На А оценка длины пути выросла со 146,88 до 148,67 м, на Б с 71,98 до 73,68 м. Если при\nсравнении разрешить единый пересчёт масштаба, ошибка А растёт с 0,51 до 0,64 м, Б —\nс 0,15 до 0,23 м. Снижение метрической ошибки связано с более точной длиной пути.')
note(.203,'Какие результаты можно переносить в TWIG','Пока это диагностический граф на CPU. Вращение задано гироскопом, глубина получена\nпо стереопаре с поправкой +1,5 пикселя. Сравнение сохраняет исходную маску видимости\nCoTracker3 и архивное окно в 12 кадров. В Balanced окно из 10 кадров и совместная оценка\nдвижения. Скорость и итоговая APE в этой конфигурации пока неизвестны.')
finish()
start('НЕЗАВИСИМАЯ ГЛУБИНА','Откуда берётся короткий шаг','Карта глубины M3ED с лидара позволяет предсказать положение точки по эталонной позе.\nПроверили 2 852 наблюдения на А и 1 028 на Б. Одну точку видно в нескольких кадрах.')
a=ax(.127,.563,.785,.187);title(a,'Сколько процентов эталонного перемещения теряется при оценке масштаба')
l=[('ideal','stereo'),('latest','lidar'),('first','lidar'),('first','stereo')]
for k,key,c in [(0,'pathA',B),(1,'pathB',G)]:
    xx=np.arange(4)+.18*(2*k-1)
    yy=[100*(1-get('attribution','k',key=key,group='all',tracker=u,depth=d))for u,d in l]
    a.bar(xx,yy,.335,color=c,label=['А','Б'][k])
    for u,v in zip(xx,yy):a.text(u,v+.25,fmt(v,1),ha='center',color=c,weight='bold')
a.set_ylim(0,12);a.set_xticks(range(4),['Проекция лидара\n+ стереоглубина','Последняя версия\n+ лидар','Первая версия\n+ лидар','Первая версия\n+ стереоглубина'])
a.legend(ncol=2,loc='upper left',frameon=False);a.set_ylabel('Недооценка, %')
note(.47,'Как читать этот опыт','Задали эталонные вращения и направления движения. Для всего отрезка подбирали один\nмножитель длины шага. При замене и точки, и глубины данными одной эталонной проекции\nполучается ровно 100 % пути по построению. Эффекты на графике не складываются.')
note(.335,'Ошибка остаётся и с глубиной лидара','Первая версия с лидаром теряет около 6 % длины на обоих участках. Медианная ошибка\nвдоль движения по модулю меньше у первой версии. По средней абсолютной ошибке выигрыш\nсоставил 0,78 и 1,23 пикселя. При этом у обеих версий сохраняется общее смещение.')
note(.198,'Где заканчивается точность проверки','Лидар видит сцену из другой точки и в другое время. После компенсации движения на границе\nобъектов возможна привязка к другой поверхности. Взяли только однородные окрестности 3 × 3.\nПри отдельном сравнении с устойчивыми треками KLT разница средних ошибок составила\nоколо 0,01 пикселя. Приписывать все 6 % самому трекеру оснований нет.')
finish()
start('ПРОВЕРКА НА КАДРАХ','Какие точки не проходят проверку','KLT стартует в той же точке и ведёт её независимо по соседним кадрам. На каждом шаге\nпроверяем возврат в предыдущий кадр. Допуск в основном опыте составил 0,5 пикселя.')
z=np.load('inputs/pathB.npz');m=z['meta'];k=(m['source']==271)&(m['target']==273)&(z['rho']>0)
keep=np.load('inputs/pathB-masks.npy')[:,2];a=ax(.063,.51,.496,.29)
a.imshow(plt.imread('inputs/frame271.png'),cmap='gray');a.axis('off')
for flag,c,symbol in [(True,'#38ffcf','o'),(False,'#ff9947','X')]:
    a.scatter(*z['src'][k&(keep==flag)].T,c=c,edgecolor='#121e2c',linewidth=.75,s=44,marker=symbol)
tx(.593,.756,'Участок Б    /    32,52 с',N,12,True)
tx(.593,.705,'○   20 прошли проверку',G,11,True)
tx(.593,.666,'×   20 отброшены',O,11,True)
tx(.593,.607,'Показаны исходные точки с глубиной.\nПроверка идёт два шага до 32,76 с.\nДля иллюстрации взят кадр с типичным\nчислом доступных наблюдений.',S,9.7)
a=ax(.125,.253,.792,.177);title(a,'Средняя ошибка первой версии вдоль параллакса относительно проекции лидара')
vals=[get('attribution','mae',key=k,group=g,depth='lidar',tracker='first')for k in ['pathA','pathB']for g in ['pass','reject']]
bars(a,vals,['А  ·  прошли','А  ·  отброшены','Б  ·  прошли','Б  ·  отброшены'],[G,O,G,O])
a.set_ylabel('Пиксели')
note(.185,'Что означает провал проверки','В отброшенной группе больше и расхождение стереоглубины с лидаром. Сам факт отказа KLT\nговорит о трудности наблюдения. Он не указывает, какой именно датчик ошибся. Отказ включает\nтакже потерю точки при прямом ходе и выход за рабочую область изображения.')
finish()
start('КОНТРОЛЬ ОТБОРА','Достаточно ли оставить меньше точек','Оставили одни и те же пары кадров. В каждой паре случайно выбирали ровно столько точек,\nсколько прошло проверку KLT. В дополнительном контроле совпадало и распределение глубин.')
for x,key,label in segments:
    a=ax(x,.553,.349,.197);title(a,label)
    q=[arr(pick('selection',key=key,tracker='first',method=s),'ape')for s in ('full_edges','random','by_depth','fb')]
    vals=[np.median(u)for u in q]
    bars(a,vals,['Все на тех\nже парах','Случайно','С учётом\nглубины','KLT'],[S,B,B,G])
    for j in [1,2]:
        a.texts[j].set_y(max(q[j])+.03*max(vals))
        a.scatter(np.arange(10)*.029+j-.13,q[j],s=7,c=N,edgecolors='white',linewidths=.3)
    a.set_ylabel('APE RMSE, м')
note(.463,'Что показали десять случайных выборок','С первой версией отбор KLT выиграл у обоих случайных вариантов во всех десяти повторах.\nВ контроле по глубине медианы 7,47 и 2,71 м против 7,15 и 2,48 м после проверки KLT.\nДесять повторов описывают случайный отбор на этих кадрах. Поездка по-прежнему одна.')
note(.328,'Насколько важен порог','Без обратной проверки получили 7,73 и 3,09 м. С допуском 1 пиксель — 7,46 и 2,50 м.\nПри 0,25 пикселя на А осталось 114 из 204 поз в крупнейшем связном фрагменте. Низкая\nошибка на таком фрагменте не даёт оснований ужесточать порог.')
note(.194,'Решение для следующего запуска','Проверить отбор с допуском 0,5 пикселя в полном TWIG. Сравнить первую версию с отбором\nи без него, а также KLT на том же наборе точек. Контролировать долю поз, время обработки,\nметрическую ошибку и форму траектории при свободном масштабе.')
tx(.062,.084,'Источники     M3ED Tree Tunnel     /     Карты глубины и калибровка',B,8.5,url='https://m3ed.io/download/')
tx(.94,.084,'Как авторы строят карты глубины',B,8.5,ha='right',url='https://github.com/daniilidis-group/m3ed/blob/main/build_system/lidar_depth/fasterlio_gt.py')
finish()
pdf.close()
