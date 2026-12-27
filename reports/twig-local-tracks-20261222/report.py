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
from measure import load,names,transverse,reference
pdf=PdfPages('TWIG-local-tracks.pdf')
i=0
def panel(x,y,w,h,cap):
    a=ax(x,y,w,h);a.set_title(cap,fontsize=10.4,pad=10)
    return a
def pick(file,**kw):
    return [r for r in read(file) if all(r[k]==v for k,v in kw.items())]
a=load('m3ed')
tr=a['id']==35;loc=np.flatnonzero(tr&(a['age']==8))[0]
adj=a['nn'][loc];obs=a['obs'][adj[adj>=0]]
orig=a['points'][obs[:,0].astype(int)];good=orig[:,3]>0
start('ЛОКАЛЬНЫЕ ТРЕКИ','Когда обратная проверка пропускает ошибку','Tree Tunnel, трек № 35. KLT ведёт и центр, и соседей. Положение центра во втором кадре\nпредсказываем по восьми соседям с глубиной и вращению по гироскопу.')
for j,(frame,cloud,pt,title)in enumerate([('start',orig[:,1:3],a['src'][loc],'Начало трека   /   58,56 с'),('end',obs[:,2:4],a['target'][loc],'Через восемь шагов   /   59,52 с')]):
    b=panel(.062+.451*j,.567,.423,.204,title)
    b.imshow(plt.imread('inputs/'+frame+'.png'),cmap='gray',vmin=0,vmax=1)
    b.scatter(*cloud[good].T,facecolors='none',edgecolors='#43ffbd',lw=1.5,s=53)
    b.scatter(*pt,marker='x',color='#ffac36',lw=2.1,s=75)
    if j:b.scatter(*a['depth'][loc,:2],facecolors='none',edgecolors='white',s=106,lw=1.7)
    b.set_xlim((350,526) if not j else (370,626));b.set_ylim((295,189) if not j else (362,199));b.axis('off')
tx(.062,.551,'На кадрах зелёным отмечены соседи, оранжевым крестом — точка KLT, белым кольцом — прогноз.',S,9.3)
b=panel(.127,.267,.792,.205,'Отклонение точки KLT по ходу одного трека')
for v,c,lab,style in [(reference(a,'bridge')(a['target']),B,'По эталонной позе','-'),(transverse(a),G,'По соседям','--'),(a['fb'],O,'Ошибка возврата KLT','-')]:
    b.plot(np.arange(1,9),v[tr][:8],style,lw=2,marker='o',ms=4,color=c,label=lab)
b.set_xticks(np.arange(1,9));b.legend(frameon=False,loc='upper left');b.set_ylabel('Пиксели');b.set_xlabel('Шаг от начала трека, по 0,12 с');b.set_ylim(0,7)
note(.191,'Что обнаружили соседи','На восьмом шаге ошибка обратного хода достигла всего 0,38 пикселя при пороге 0,5.\nПри этом поперечное отклонение от линии, предсказанной по соседям, составило 6,28 пикселя.\nПо эталонным позам получилось 6,11. Пример выбран для иллюстрации по известным ошибкам.\nНа девятом шаге надёжный локальный прогноз уже недоступен.')
finish()
start('ДВА НАПРАВЛЕНИЯ ОШИБКИ','Почему оставили исходную координату KLT','По движению камеры можно проверить, лежит ли точка на ожидаемой линии. Положение\nвдоль линии зависит от глубины. Обе составляющие проверили на 6 938 проекциях лидара.')
def barpair(aa,x,y,cap):
    r=np.arange(6)
    for k,(v,c) in enumerate([(x,B),(y,G)]):
        h=r+(k-.5)*.32
        aa.barh(h,v,.285,color=c)
        for z,u in zip(h,v):aa.text(u+.025*max(max(x),max(y)),z,fmt(u),va='center',fontsize=8)
    aa.set_yticks(r, list(names.values()) if cap else ['']*6)
    aa.invert_yaxis();aa.set_xlim(0,1.25*max(max(x),max(y)));aa.grid(axis='y',visible=False)
    aa.set_xlabel('Средняя абсолютная ошибка, пикс.')
tx(.22,.80,'━  Исходная точка KLT',B,10,True);tx(.56,.80,'━  Прогноз по соседям',G,10,True)
for j,(key,title)in enumerate([('cross','Поперёк эпиполярной линии'),('along','Вдоль эпиполярной линии')]):
    aa=panel(.196+.385*j,.455,.348,.277,title)
    barpair(aa,arr(pick('components',mode='bridge',method='klt'),key),arr(pick('components',mode='bridge',method='depth'),key),j==0)
note(.384,'Где возникает расхождение','В четырёх случаях из шести замена координаты на прогноз соседей увеличила среднюю\nдвумерную ошибку. На Tree Tunnel она выросла с 3,29 до 3,93 пикселя. Проекция лидара\nтоже подвержена ошибке синхронизации, привязки к поверхности и позы.')
note(.252,'Как проверяли один трек','В радиусе 60 пикселей от исходной точки берём до 16 соседей SuperPoint того же возраста.\nПо пяти и более соседям со стереоглубиной оцениваем перенос камеры при заданном вращении.\nЦентр исключён. По этому движению строим линию для центра и измеряем расстояние до неё.')
note(.126,'Граница применимости','Нарушение геометрии может быть связано с ошибкой позы или калибровки. Даже большое\nотклонение само по себе не доказывает, что трекер перешёл на другой объект.')
finish()
start('ПРОГНОЗ НА СЛЕДУЮЩИЙ КАДР','Какой из двух треков выйдет за допуск','На текущем кадре обе точки укладываются в 2 пикселя по поперечной ошибке. Через 0,12 с\nодна выходит за допуск. Считаем, как часто у неё заранее был больший сигнал ошибки.')
rows=pick('validate/global',mode='bridge',sample='onset')
tx(.095,.809,'━  Соседи',G,10,True);tx(.361,.809,'━  Весь кадр',B,10,True);tx(.625,.809,'━  Обратный ход KLT',O,10,True)
b=panel(.207,.441,.711,.30,'Доля верно упорядоченных пар точек на новых фрагментах')
for k,(key,c)in enumerate([('local',G),('global_score',B),('fb',O)]):
    h=np.arange(6)+(k-1)*.243;v=arr(rows,key)*100
    b.barh(h,v,.209,color=c)
    for yy,xx in zip(h,v):b.text(xx+.9,yy,fmt(xx,1)+' %',va='center',fontsize=8)
b.set_yticks(range(6),list(names.values()));b.invert_yaxis();b.set_xlim(0,100);b.grid(axis='y',visible=False)
b.axvline(50,c=N,ls='--',lw=1);b.set_xlabel('Доля, %     /     пунктир — случайный выбор')
note(.37,'Две проверки геометрии','В локальном варианте используем соседей, выбранных в момент рождения трека. В варианте\nпо всему кадру берём другие штатные точки SuperPoint с глубиной. Обе проверки исключают\nцентр. Сравнение ограничено точками, для которых доступны все три сигнала.')
note(.238,'Что повторилось','На четырёх автомобильных отрезках локальная проверка снова опередила обе альтернативы.\nНа Spot выше результат обратного хода. Для каждой пары точек начало и конец трека совпадают\nпо времени. В сравнение вошли только точки, которые KLT довёл до следующего кадра.')
note(.121,'Ограничение','Это ранжирование двух точек. Доля правильных решений для отдельного трека пока неизвестна.')
finish()
start('ТРАЕКТОРИЯ','Сколько даёт история трека','На каждом из шести новых отрезков восстановлены все 84 позы. Граф оценивает перенос\nпри фиксированных вращениях по гироскопу и глубинах из стереопары. Координаты KLT сохранены.')
tx(.10,.798,'━  История отклонений каждого трека',G,10,True);tx(.59,.798,'━  Только возраст трека',B,10,True)
for j,w in enumerate(['30','9']):
    b=panel(.202+.384*j,.478,.34,.247,'До '+w+' шагов   /   '+('3,60 с' if j==0 else '1,08 с'))
    base=arr(pick('validate/nav',window=w,method='klt'),'ape')
    for k,(rows,c)in enumerate([(pick('validate/nav',window=w,method='cross_max'),G),(pick('validate/transfer',window=w,method='shared'),B)]):
        dif=(1-arr(rows,'ape')/base)*100
        h=np.arange(6)+(k-.5)*.34;b.barh(h,dif,.30,color=c)
        for v,y in zip(dif,h):b.text(v+(.27 if v>=0 else -.27),y,fmt(v,1),va='center',ha='left' if v>=0 else 'right',fontsize=8)
    b.set_yticks(range(6),list(names.values()) if not j else ['']*6)
    b.grid(axis='y',visible=False);b.axvline(0,c=N,lw=.8);b.invert_yaxis();b.set_xlim(-8.1,10.8)
    b.set_xlabel('Снижение APE, %     /     правее нуля лучше')
note(.408,'База для каждого графика — KLT с тем же лимитом длины','Сравнили два способа снизить вес подозрительных наблюдений. Первый учитывает наибольшее\nпоперечное отклонение по соседям с начала трека. Второй использует общий средний вес\nдля каждого возраста, рассчитанный по первым шести отрезкам. Соседи при запуске ему не нужны.')
note(.269,'Продление треков пока не окупается','На всех шести отрезках обычный KLT с лимитом 9 шагов дал меньшую APE, чем вариант до 30\nс весом по возрасту. При коротком лимите вес по возрасту помог на четырёх записях автомобиля\nи немного ухудшил обе записи Spot. На Tree Tunnel индивидуальная история дала 1,17 м\nпри 1,27 м у обычного KLT. На Ponds Long ошибка выросла с 1,57 до 1,62 м.')
note(.135,'Границы проверки','Каждый отрезок длится 9,96 с. Это две выборки из тех же записей и упрощённый граф.\nДля полного TWIG с совместной оценкой вращения и смещения гироскопа вывод остаётся открытым.')
finish()
pdf.close()
