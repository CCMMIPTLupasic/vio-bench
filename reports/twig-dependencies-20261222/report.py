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
names=dict(m3ed='Tree Tunnel',ponds='Ponds Short',sand='Sand 1',city='UCity',summer='FoMo · лето',winter='FoMo · зима',rosario='Rosario 03',spot_easy='Spot Easy 1',spot_hard='Spot Hard',easy2='Spot Easy 2',road1='Spot Road 1',plaza='Spot Penno',mh05='EuRoC · MH 05')
cars=list(names)[:4];other=list(names)[4:7];spot=list(names)[7:12]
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
    tx(.062,.044,'Диагностика ошибок     /     KLT, гироскоп и скорость',S,8.5)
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
def panel(z,title):
    z.set_title(title,pad=10,fontsize=11)
from base import speeds,imu,get
def pick(file,**args):
    return [r for r in read(file)if all(r[k]==v for k,v in args.items())]
def page1():
    start('ОКРЕСТНОСТЬ ТОЧКИ','Как радиус влияет на траекторию','На девяти фрагментах M3ED заменили глубину в центре точки на гармоническое среднее\nвалидных глубин в круге. Сравнение проведено в отдельной ветке KLT с синхронизацией.')
    metric(.062,.784,'9 из 9','записей с меньшей APE')
    metric(.37,.784,'−8,68 %','среднее изменение APE')
    metric(.67,.784,'−4,49 %','медиана по записям')
    y=np.arange(9)
    a=ax(.218,.312,.676,.327)
    for k,(radius,c)in enumerate([(5,B),(20,G)]):
        v=-arr(pick('effects',model='avg'+str(radius)),'pct')
        a.barh(y+(.17 if k else -.17),v,height=.31,label=f'Радиус {radius} px',color=c)
        if k:
            for j,w in enumerate(v):a.text(w+.4,j+.17,fmt(w,1),va='center',color=c,weight='bold',size=8.5)
    a.set_yticks(y,[names[n]for n in cars+spot]);a.invert_yaxis();a.set_xlim(-.15,26);a.grid(axis='y',visible=False)
    a.legend(loc='lower left',bbox_to_anchor=(0,1.005),frameon=False,ncol=2)
    tx(.062,.696,'Снижение ошибки траектории относительно центрального пикселя, %',N,12,True)
    note(.251,'Почти весь выигрыш связан с масштабом','Для радиуса 20 px измерили, насколько каждая траектория растянулась относительно\nисходной. Если применить к исходной траектории медианный коэффициент остальных\nвосьми записей, APE снизится на 8,39%. Эталон при выборе коэффициента не использовали.')
    tx(.062,.112,'На каждой записи использован один и тот же радиус. Вариант 20 px выбран после сравнения\nчетырёх радиусов на этих данных. Перенос в основную ветку TWIG ещё не проверен.',S,9.5)
    finish()
def page2():
    start('КОНТРОЛЬ МАСШТАБА','Что изменилось в геометрии пути','Сравнили три расчёта. Первый сохраняет метрический масштаб. Во втором исходный путь\nрастянут на один коэффициент. В третьем совмещение с эталоном разрешает менять масштаб.')
    rows=[r for r in pick('summary',group='all') if r['model'].startswith('avg')]
    a=ax(.126,.54,.79,.208);x=np.arange(4)
    for j,(k,c,title) in enumerate([('ape',G,'APE, фиксированный масштаб'),('shared',B,'Масштаб по 8 записям'),('sim3',O,'После подгонки масштаба')]):
        a.bar(x+(j-1)*.25,arr(rows,k),width=.23,color=c,label=title)
    a.axhline(0,color=N,lw=.8);a.set_xticks(x,['2 px','5 px','10 px','20 px']);a.grid(axis='x',visible=False)
    a.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.05,1.01),ncol=3,fontsize=8)
    tx(.062,.81,'Изменение ошибки, %   ·   отрицательные значения лучше',N,12,True)
    tx(.062,.485,'При 20 px продольная ошибка на отрезках по 10 с снизилась на 10,97%, поперечная\nвыросла на 1,05%. После подгонки масштаба по эталону ошибка выросла на 2,01%.',S,10.6)
    note(.387,'Пример Tree Tunnel','APE снизилась с 4,31 до 3,42 м. Если растянуть исходный путь на 0,99%, как в новом\nрешении, получится 3,40 м. Суммарный эффект локальных поправок в этом примере мал.')
    note(.248,'Что не дало выигрыша','Проверили ещё три варианта весов. Первый учитывает разброс глубины. Во втором\nи третьем оцениваем риск ошибки глубины свыше 20% по окрестности, с признаками\nтрекера и без них. Изменения APE лежат в пределах от +0,04% до +0,07%.')
    finish()
def page3():
    start('ДИАГНОСТИКА ГЛУБИНЫ','Где окрестность действительно помогает','Из первого кадра переносим 3D-точку LiDAR в следующий по эталонной позе. Сравниваем\nеё глубину со стереооценкой в месте, куда пришёл KLT. Используем одни и те же точки.')
    a=ax(.12,.537,.79,.214)
    for n,c in zip(cars,[G,B,O,P]):
        r=pick('depth_radii',route=n,group='paired');v=arr(r,'mean')
        a.plot([0,2,5,10,20],100*(v/v[0]-1),color=c,marker='o',ms=4,label=names[n])
    a.set_xticks([0,2,5,10,20]);a.set_xlabel('Радиус, px');a.axhline(0,c=S,lw=.7)
    a.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.02,1.01),ncol=4,fontsize=9)
    tx(.062,.812,'Изменение средней относительной ошибки глубины, %   ·   ниже лучше',N,11.8,True)
    tx(.062,.461,'При 5 px на Tree Tunnel ошибка глубины снизилась с 9,61 до 8,64%, на Ponds Short\nс 10,05 до 8,94%, на Sand 1 с 11,61 до 10,83%. На UCity с 24,84 до 24,50%, здесь\nтолько 2 198 сравнений. Для трёх остальных записей их от 135 до 226 тысяч.',N,10.5)
    note(.337,'Как учитывать неопределённость','В круге радиуса 5 px измерили размах между 10-м и 90-м процентилями обратной глубины,\nделённый на её медиану. На Tree Tunnel в пятой части точек с наименьшим разбросом\nошибка глубины больше 20% встретилась в 0,9% случаев. При большом разбросе — в 29,4%.')
    tx(.062,.177,'Точность прогноза меняется от сцены к сцене. На Sand 1 эти доли равны 10,7 и 26,5%.\nЕсли центральная глубина отсутствует, у восстановленных по кругу 5 px точек на Tree Tunnel\nсредняя относительная ошибка достигает 31,9%. В проверке APE такие точки не добавлялись.',S,10.3)
    finish()
def page4():
    start('МОДЕЛЬ ТРЕКЕРА','Что говорит промах в пикселях','На Middlebury есть разметка движения. Ошибку трекера измеряем напрямую. На M3ED\nиспользуем отклонение от проекции LiDAR. В него входят и ошибки эталонной геометрии.')
    tx(.063,.796,'Распределение двумерной ошибки на новых сценах',N,12,True)
    a=ax(.277,.554,.611,.197)
    labels=['Гаусс','Лаплас','Гамма по радиусу','Смесь Гаусса','Степенная эксп.','Коши','Стьюдент','С учётом риска']
    vals=[arr(read('pixel_tail'),k).mean()for k in ('gauss','laplace','gamma','mix','power','cauchy','student','conditional')]
    a.barh(range(8),vals,color=[S]*5+[B,B,G],height=.62);a.set_yticks(range(8),labels);a.invert_yaxis();a.grid(axis='y',visible=False)
    a.axvline(0,color=N,lw=.6);a.set_xlim(-1.55,3.55)
    for j,v in enumerate(vals):a.text(v+(.06 if v>=0 else -.06),j,fmt(v,3),size=8,ha='left' if v>=0 else 'right',va='center')
    tx(.062,.499,'Средний штраф −log плотности на отложенной сцене. Чем меньше, тем лучше. Форма\nСтьюдента близка к Коши. Если ширину распределения связать с ошибкой возврата\nи изменением яркости в окне KLT, средний штраф снижается ещё на 0,19.',S,10.5)
    tx(.062,.369,'Как получить распределение обратной глубины',G,12,True)
    tx(.079,.321,r'$p(u\mid H,F)\propto (1+\Vert u-\hat u\Vert^2/(\nu\,s(H,F)^2))^{-(\nu+2)/2}$',B,13)
    tx(.079,.263,r'$p(\rho)=\sum_{u\in D}w_u\,\delta(\rho-1/Z_u),\quad w_u=p(u\mid H,F)/\sum_{v\in D}p(v\mid H,F)$',B,12)
    tx(.062,.198,'Здесь û — пиксель KLT, H — изменение яркости, F — ошибка возврата. D содержит пиксели\nс глубиной в радиусе 5 px. При ν = 1,23 взвешенное среднее обратной глубины даёт\nошибку 9,33% на Tree Tunnel. У равномерного среднего 8,64%. Параметры, полученные\nна Middlebury, пока не обеспечили преимущества на этих четырёх фрагментах.',N,10.4)
    finish()
def page5():
    start('TREE TUNNEL','На высокой скорости больше разброс','На скорости от 8 м/с собрано 612 из 1 181 секундного окна. Проверяем, сохраняется ли\nзависимость, если каждому диапазону скорости дать одинаковый вес.')
    d=get('m3ed','v10');x=d[:,1];y=d[:,3]
    for j in [0,1]:
        a=ax(.126+.444*j,.559,.342,.185);yy=y if not j else abs(y)
        a.scatter(x,yy,color=G,s=4,alpha=.35,lw=0,rasterized=True)
        a.axhline(0,color=S,lw=.7)
        g=pick('bins',route='m3ed',kind='v10',view='abs' if j else 'signed',scheme='width')
        a.plot(arr(g,'x'),arr(g,'mean'),marker='o',ms=4,color=O,lw=1.6)
        a.set_xlabel('Эталонная скорость, м/с');panel(a,['Ошибка со знаком, м/с','Модуль ошибки, м/с'][j])
    tx(.062,.48,'Оранжевая линия соединяет средние по диапазонам. Корреляция Спирмена равна −0,012\nдля знаковой ошибки и +0,351 для её модуля. Линейная корреляция с модулем ошибки\nсоставила +0,345, при равном весе диапазонов +0,408.',N,10.6)
    metric(.062,.368,'0,112 м/с','ниже 7 м/с   ·   360 окон')
    metric(.36,.368,'0,199 м/с','7–8 м/с   ·   209 окон')
    metric(.66,.368,'0,242 м/с','от 8 м/с   ·   612 окон',O)
    note(.24,'Есть ли отдельный тренд выше 8 м/с?','В этом диапазоне ρ = 0,145, ориентировочный 95% интервал от −0,07 до +0,34. Убедительных\nоснований продолжать тренд вверх нет. На всей записи после исключения остановок\nи перекрывающихся окон ρ снизилась до 0,143. На малых скоростях данных немного.')
    finish()
def corpanel(ns,kind,y,h,second=False):
    a=ax(.224,y,.415,h);b=ax(.73,y,.187,h);loc=np.arange(len(ns))
    r=[pick('clouds',kind=kind,view='abs',route=n)[0]for n in ns]
    v=arr(r,'rho')
    a.hlines(loc,arr(r,'lo'),arr(r,'hi'),color='#83b7b1',lw=2)
    a.scatter(v,loc,color=G,s=24)
    if second:
        z=[pick('motion',route=n,group='moving_independent')[0] for n in ns]
        a.scatter(arr(z,'absolute'),loc,marker='x',s=30,c=O)
    a.set_yticks(loc,[names[n]for n in ns]);a.set_xlim(-.45,1.02)
    b.barh(loc,arr(r,'excess'),color=[B if float(t['q'])<=.05 else '#adc2d1'for t in r],height=.62)
    b.set_yticks(loc,['']*len(ns));b.xaxis.set_major_locator(MaxNLocator(4))
    for z in [a,b]:
        z.set_ylim(len(ns)-.5,-.5);z.axvline(0,color=S,lw=.6);z.grid(axis='y',visible=False)
    panel(a,'Корреляция Спирмена');panel(b,'Информация, бит')
def page6():
    start('СКОРОСТЬ НА 12 ЗАПИСЯХ','Где скорость связана с ошибкой','Сравниваем эталонную скорость и модуль ошибки за 1 с. Зелёная точка — все окна,\nотрезок — 95% интервал по временным блокам. Крест — окна без перекрытия при v > 0,3 м/с.')
    corpanel(speeds,'v10',.407,.352,True)
    tx(.062,.341,'Справа показана взаимная информация сверх фона случайных перестановок. Тёмным\nвыделены результаты с q ≤ 0,05. На 11 из 12 записей есть связь, которая может отражать\nв том числе чередование остановок и движения. На летнем FoMo связи не обнаружено.',S,10.4)
    note(.226,'Как меняется общая картина','Медиана ρ по записям падает с 0,45 до 0,25 после исключения остановок и перекрытий.\nВ UCity она падает с 0,80 до 0,18. При замене эталона на предыдущую оценку скорости\nмодель переменного разброса улучшает прогноз на 6 из 12 записей. Её пока рано внедрять.')
    finish()
def page7():
    start('ГИРОСКОП НА 10 ЗАПИСЯХ','Темп поворота и ошибка гироскопа','Взяли модули угловой скорости и ошибки за 0,1 с вокруг вертикали. Смещение из эталона\nEuRoC в этой проверке не вычитается. Показаны те же оценки, что для скорости.')
    corpanel(imu,'short',.491,.265)
    tx(.062,.427,'На пяти фрагментах Spot значения ρ лежат в пределах 0,22–0,25. На автомобилях M3ED\nразброс больше, от −0,01 до 0,17. На UCity при ρ = 0,058 взаимная информация\nвыше фона на 0,118 бита. Такой результат возможен при изменении разброса ошибки.',S,10.4)
    note(.298,'Tree Tunnel','Корреляция модуля ошибки гироскопа с темпом поворота равна 0,103. С линейной\nскоростью она равна 0,042, а взаимная информация сверх фона около 0,001 бита.\nРост ошибки линейной скорости не удаётся объяснить этой связью.')
    tx(.062,.151,'Для FoMo и Rosario в архиве нет эталона ориентации. В HTML по этим записям показано\nрасхождение гироскопа с поворотом по точкам PnP. Оба источника могут ошибаться.',S,10.3)
    finish()
def page8():
    start('ХВОСТЫ РАСПРЕДЕЛЕНИЙ','Какой закон лучше переносится','Сравниваем штраф −log плотности на отложенных отрезках. Внутри записи форма закона\nоценена по четырём из пяти частей. При переносе её оцениваем по другим записям.')
    labels=['Гаусс','Лаплас','Стьюдент','Коши','Гамма','Степенная эксп.','Смесь Гаусса']
    for j,kind in enumerate(['v10','short']):
        a=ax(.222,.589-.27*j,.685,.163)
        for k,(mode,c)in enumerate([('within',B),('route',G)]):
            r=pick('tail_summary',kind=kind,mode=mode)
            a.barh(np.arange(7)+(.17 if k else -.17),arr(r,'mean'),height=.32,color=c,label=['Внутри записи','Форма с других записей'][k])
        a.set_yticks(range(7),labels);a.invert_yaxis();a.grid(axis='y',visible=False);a.axvline(0,c=S,lw=.8)
        panel(a,['Скорость  ·  12 записей','Гироскоп  ·  10 записей'][j])
        if j==0:a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,1.01),ncol=2,fontsize=8)
    tx(.062,.813,'Изменение среднего штрафа относительно Лапласа   ·   слева от нуля лучше',N,11.4,True)
    tx(.062,.257,'Для скорости Лаплас победил на 6 из 12 записей внутри маршрута и на 7 из 12 при переносе\nформы. У гамма-модели средний выигрыш внутри записи 0,055, без UCity всего 0,005.\nНа зимнем FoMo лучше всего Коши. Гамма выиграла на Spot Easy 2 и Road 1 внутри записи.',N,10.4)
    tx(.062,.138,'Для гироскопа средний штраф при переносе у Стьюдента ниже, чем у Лапласа, на 0,014.\nСмесь двух нормальных распределений и обобщённое нормальное близки, выигрыш 0,012.',S,10.3)
    finish()
def page9():
    start('ВОСПРОИЗВОДИМОСТЬ','Как устроены проверки','Для каждой визуализации доступны численные значения и код. В HTML можно переключать\nвременные интервалы, знак ошибки и способ группировки наблюдений.')
    note(.793,'Трекинг и глубина','На Middlebury использованы 4 023 точки после обратной проверки KLT. Модель обучается\nна семи сценах, проверяется на восьмой. В M3ED контрольная точка LiDAR должна иметь\nне менее пяти соседних измерений в окне 3 × 3 с отношением глубин меньше 1,1. Проверка\nтребует неподвижности точки и точной привязки времени. Это приближённый эталон.')
    note(.636,'Оценка пути','В ветке KLT использованы сохранённые треки, стартовые позы и поправки IMU. Для каждой\nопоры пересчитана обратная глубина по стереопаре с поправкой диспаратности +1,5 px.\nВсе варианты оценены на одних метках после совмещения SE(3). Усреднены логарифмы\nотношений APE с равным весом записей. Для проверки формы отдельно разрешён масштаб.')
    note(.474,'Облака точек','Скорость измерена по хорде траектории. Для Spot взята ветка KLT, для остальных — TWIG\nиз сохранённого графа. Информация рассчитана по квартилям обеих переменных, вычтен\nфон 999 перестановок блоков по 5 с. Поправка Бенджамини и Хохберга охватывает 184 теста.\nУ рядов могут быть общие временные тренды. Значения q служат ориентиром.')
    note(.313,'Распределения','Для скорости взяты неперекрывающиеся окна по 1 с, для гироскопа по 0,1 с. Сравнение\nформ использует общий устойчивый центр, ширина оценивается на обучающих частях\nцелевой записи. У гамма-модели модуль отклонения имеет гамма-распределение, знаки\nравновероятны. Гамма описывает и другие формы пика, хвост у неё экспоненциальный.')
    for x,label,url in [(.062,'Middlebury Flow','https://vision.middlebury.edu/flow/data/'),(.36,'M3ED','https://m3ed.io/data_overview/folderst/'),(.565,'EuRoC MAV','https://projects.asl.ethz.ch/datasets/euroc-mav/'),(.77,'Графики','TWIG-clouds.html')]:
        tx(x,.119,label+' ↗',B,10.5,True,url=url)
    finish()
if __name__=='__main__':
    i=0
    with PdfPages('TWIG-dependencies.pdf',metadata={'Title':'TWIG-VIO · Глубина, скорость и форма ошибок'})as pdf:
        for page in [page1,page2,page3,page4,page5,page6,page7,page8,page9]:page()
