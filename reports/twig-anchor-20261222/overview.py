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
    tx(.062,.044,'Масштаб стереоодометрии     /     M3ED  •  KLT',S,8.5)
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
names.update(long='Ponds Long',penno='Penno Day',penno_night='Penno Night',ritten='Rittenhouse',hall_day='City Hall Day',hall_night='City Hall Night')
ns=cars+spot+['long','penno','penno_night','ritten','hall_day','hall_night']
metrics=read('metrics')
k='px_full_interval_affine'
def vals(key,field='ape'):
    return arr([next(row for row in metrics if row['model']==key and row['route']==n) for n in ns],field)
a0=vals('base');a=vals(k);rel=100*(1-a/a0)
i=0
pdf=PdfPages('TWIG-anchors.pdf')
start('ТОЧНОСТЬ','Поправка масштаба снизила ошибку пути','15 фрагментов M3ED   /   KLT и стерео   /   единая настройка для всех записей')
metric(.065,.815,'−37,9%','среднее по отношениям APE')
metric(.41,.815,'−21,1%','медиана изменений')
metric(.72,.815,'−0,6%','после подгонки масштаба',S)
tx(.065,.715,'Снижение APE относительно базы, %',N,11.5,True)
tx(.69,.715,'База, м',S,10,True,ha='right');tx(.815,.715,'Метод, м',G,10,True,ha='right');tx(.938,.715,'Выигрыш',S,10,True,ha='right')
for j,n in enumerate(ns):
    y=.671-j*.0303
    tx(.065,y,names[n],N,9.6)
    f.add_artist(mpl.patches.Rectangle((.264,y-.011),.295,.009,transform=f.transFigure,color=L))
    f.add_artist(mpl.patches.Rectangle((.264,y-.011),.295*rel[j]/80,.009,transform=f.transFigure,color=G))
    for pos,val,c in [(.69,fmt(a0[j]),S),(.815,fmt(a[j]),G),(.938,fmt(rel[j],1)+'%',N)]:tx(pos,y,val,c,9.6,c==G,ha='right')
note(.199,'Что измерено','APE — среднеквадратичная ошибка позиции после совмещения поворотом и переносом.\nМасштаб при оценке фиксирован. У каждого фрагмента одинаковый вес в геометрическом\nсреднем отношений. После удаления двух лучших результатов снижение составляет 28,0%.')
tx(.062,.101,'Результаты относятся к ветке KLT. Все 15 записей уже использовались в исследовании.',O,9.6,True)
finish()
start('ДАННЫЕ','У смещения есть пространственная структура','Сверка с LiDAR на четырёх записях. Положительный остаток означает заниженную глубину.')
tx(.065,.816,'Остаток диспаратности по горизонтали кадра, пиксели',N,12,True)
tx(.065,.78,'●   LiDAR и стерео',B,10,True);tx(.335,.78,'—   Оценка по трекам',O,10,True);tx(.665,.78,'—   Применённая поправка',G,10,True)
rows=read('spatial')
for j,n in enumerate(cars):
    g=ax(.11+(j%2)*.455,.56-.236*(j//2),.36,.157)
    r=[v for v in rows if v['route']==n and v['axis']=='x' and v['subset']=='stable']
    for key,c,marker in [('pred',O,''),('applied',G,''),('px',B,'o')]:
        g.plot(arr(r,'x'),arr(r,key),c=c,marker=marker,lw=1.6,ms=4)
    g.set_title(names[n],fontsize=10);g.set_xlim(128,640);g.set_xticks([160,320,480,640])
    g.yaxis.set_major_locator(MaxNLocator(4))
    if j>=2:g.set_xlabel('Координата x, пиксели')
note(.24,'Вклад отбора невелик на Ponds Short и Sand','Для каждого трека искали другой пиксель в том же кадре с расхождением по эталонной\nдиспаратности до 0,125 пикселя. На устойчивых участках медиана парной разницы составила\n0,09 и 0,60 пункта при ошибке самих опор 6,12 и 8,64. Шкала — 100 × ln(d / d_ref).')
tx(.062,.128,'На графиках показаны медианы по полосам шириной 64 пикселя. Из 3 819 пересечений LiDAR и KLT\nстрогую проверку прошли 165, 314, 172 и 2. Для графиков взяты все устойчивые пиксели с допустимой\nстереоглубиной. У UCity таких пикселей 1 996. Точные сравнения по двум трекам ненадёжны.',S,9.2)
finish()
start('МОДЕЛЬ','Как оценить общую ошибку глубины','Два расчёта на тройке кадров. Новая оценка влияет на движение со следующей тройки.')
note(.815,'1    Уточняем движение по опорам с заметным смещением','У исходной стереодиспаратности уже есть поправка +1,5 пикселя. Общий остаток q берём\nиз предыдущей тройки. При положительном q глубина и длина шага увеличиваются.')
tx(.12,.724,r'$d_i=d_i^{raw}+1.5,\qquad \rho_i=(d_i-q)/fB,\qquad Z_i=1/\rho_i$',B,15)
note(.649,'2    Оцениваем ошибку на всех доступных соответствиях KLT','Пусть b — общий сдвиг, а s — его изменение вдоль горизонтали. На точках разной глубины\nодинаковая ошибка в пикселях даёт разную относительную ошибку расстояния. Это помогает\nразделить сдвиг диспаратности и изменение длины шага.')
tx(.12,.539,r'$x_i=(u_i-c_x)/f_x,\qquad \rho_i^{cal}=(d_i-b-sx_i)/fB$',B,15)
tx(.12,.478,r'$\min_{\delta p,\delta\theta}\ E_{gyro}+E_{pose}+\|\delta\theta\|^2_{P^{-1}}+\sum_i w_i\log(1+\|W_i r_i\|^2/\sigma_{pix}^2)$',N,13.2)
tx(.065,.417,'Вектор δp включает два поворота, поправку к смещению гироскопа и множитель переноса.\nδθ уточняет пару (b, s). Невязка r — ошибка проекции в пикселях. W учитывает шум глубины\nвдоль движения точки, w ограничивает суммарный вклад зависимых треков. Выполняем пять\nитераций с пересчётом весов. Ковариацию P берём из обратной матрицы нормальных уравнений.',S,9.8)
note(.291,'3    Ограничиваем влияние пространственной ошибки','На левом и правом краях получаем две оценки. Из интервала между ними выбираем ближайшее\nк нулю значение. При разных знаках q равна нулю. Это консервативное правило проверяли\nпосле наблюдения регресса на Tree Tunnel. У него нет гарантии статистической оптимальности.')
tx(.12,.174,r'$q=\mathrm{sign}(b)\,\max(0,\ |b|-|s|\,320/f_x)$',G,15)
tx(.065,.111,'Формула для центрированной камеры 640 × 400. Параметры шума — 0,5 пикселя по диспаратности\nи 0,7 пикселя по изображению. В калибровке участвуют только тройки с принятым решением.',S,9.4)
finish()
start('СРАВНЕНИЕ','Какие изменения дали выигрыш','Изменение геометрического среднего APE на 15 фрагментах. Левее нуля — лучше.')
labels=[('px_lag','Калибровка только по опорам'),('state','Фильтр по окрестности 20 px'),('avg20','Усреднение в радиусе 20 px'),('positive','Только увеличение глубины'),('fixed_px_full_interval_affine','Постоянный масштаб с других записей'),('px_full_noise','Все треки, общий сдвиг'),('px_full_affine','Все треки, сдвиг и наклон'),(k,'Общая часть поправки')]
g=ax(.515,.523,.398,.281);summary=read('summary')
for j,(key,label) in enumerate(labels):
    r=next(v for v in summary if v['model']==key and v['group']=='all')
    val=float(r['ape']);c=G if key==k else O if val>0 else B
    g.barh(j,val,color=c,height=.56);g.text(val+(-1 if val<0 else 1),j,fmt(val,1)+'%',va='center',ha='right' if val<0 else 'left',color=c,fontsize=9,weight='bold')
g.set_xlim(-54,19);g.set_ylim(len(labels)-.5,-.5);g.axvline(0,color=S,lw=.8);g.set_yticks(range(len(labels)),[v[1] for v in labels],fontsize=10);g.grid(axis='y',visible=False)
note(.458,'Зачем ограничивать поправку','Без ограничения наклон даёт лучший средний результат из двух вариантов, но на Tree Tunnel\nAPE растёт с 4,31 до 6,78 м. При ограничении получаем 3,53 м. На UCity цена этого выбора —\n3,19 м вместо 1,35 м. Параметры едины для всех маршрутов.')
note(.326,'Как отделить масштаб от формы','Если растянуть исходную траекторию на один коэффициент, подобранный по результату нового\nварианта на той же записи, снижение APE составит 36,6%. Сам алгоритм даёт 37,9%. Почти весь\nвыигрыш связан с общей длиной траектории. Для такой проверки нужен конец записи.')
note(.193,'Проверка с постоянным коэффициентом','Для каждого из первых девяти фрагментов берём медиану растяжения по остальным восьми.\nДля дополнительных шести фиксируем медиану первых девяти. Относительно этого контроля\nновая оценка снижает APE на 22,1%, но выигрывает лишь на 8 из 15 фрагментов.')
finish()
start('УСТОЙЧИВОСТЬ','Где оценка пока ненадёжна','При замене начала записи и сдвиге входной диспаратности проявились два разных ограничения.')
metric(.065,.806,'14 из 15','лучше при повторном старте')
metric(.41,.806,'−27,2%','среднее изменение APE')
metric(.72,.806,'+43,5%','City Hall Night',O)
note(.702,'Повторный старт с середины фрагмента','Заново запустили решатель и оценку масштаба на второй половине сохранённых входов.\nНа City Hall Night APE выросла с 9,44 до 13,54 м. На полной записи лишь 60 из 300 троек имели\nдостаточно опор. Слабое покрытие — возможное объяснение, причинную связь ещё нужно проверить.')
tx(.065,.568,'Tree Tunnel   /   искусственный сдвиг после отбора KLT',N,12,True)
g=ax(.125,.33,.755,.187);g.set_ylabel('APE, м')
for j,(lab,key,src,c) in enumerate([('Общая часть',k,'injected_interval',G),('Нижняя граница','px_full_interval_lower_affine','injected_lower',B)]):
    rows=[v for v in read(src)if v['route']=='m3ed']
    y=[float(rows[0]['ape']),vals(key)[0],float(rows[1]['ape'])]
    xp=np.arange(3)+(j-.5)*.315
    g.bar(xp,y,width=.29,label=lab,color=c)
    for x,v in zip(xp,y):g.text(x,v+.35,fmt(v),ha='center',color=c,fontsize=9,weight='bold')
g.set_xticks(range(3),['−0,5 пикселя','Без сдвига','+0,5 пикселя']);g.set_ylim(0,15);g.legend(frameon=False,loc='upper right');g.grid(axis='x',visible=False)
note(.266,'Оценка видит сдвиг, ограничение теряет его часть','На четырёх записях оценка b воспроизводит от 98,6 до 99,2% добавленного сдвига по медиане.\nУ Tree Tunnel интервал может пересекать ноль. Тогда правило пропускает нужную коррекцию.\nЕсли всегда брать нижнюю границу, этот сбой исчезает, но повторный старт хуже на 5 из 15.')
tx(.063,.138,'Изменены только входы решателя. Треки, синхронизация, начальный перенос и оптические поправки\nсохранены. Это проверка чувствительности, которая не воспроизводит полную перекалибровку камеры.\nРезультат требует проверки на других стереокамерах. Для прямого RGB-D модель не проверялась.',S,9.3)
finish()
pdf.close()
