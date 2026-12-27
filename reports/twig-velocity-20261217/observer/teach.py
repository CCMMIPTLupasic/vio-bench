"""Rebuild the self-contained TWIG-VIO introduction from the frozen package."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from walkthrough import sample,root
import csv,io,zipfile,numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
navy='#142F43';blue='#195C92';teal='#00796F';grey='#496479';gold='#AD5224';grid='#DCE7ED';ice='#EEF5FA';mint='#E6F5F1'
W,H=1000,655
def box(x,y,w,h):return [x/W,1-(y+h)/H,w/W,h/H]
def txt(x,y,text,size=13,c=navy,b=False,ha='left',mono=False):
 return fig.text(x/W,1-y/H,text,ha=ha,va='top',weight='bold' if b else 'normal',size=size,color=c,fontfamily='DejaVu Sans Mono' if mono else 'DejaVu Sans',linespacing=1.42)
def rule(x,y,u,v,c=grid,l=1):
 fig.add_artist(Line2D([x/W,u/W],[1-y/H,1-v/H],transform=fig.transFigure,lw=l,color=c))
def rect(x,y,w,h,c=ice):
 fig.add_artist(FancyBboxPatch((x/W,1-(y+h)/H),w/W,h/H,boxstyle='round,pad=0.003,rounding_size=0.013',facecolor=c,edgecolor='none',transform=fig.transFigure,zorder=-2))
def arrow(x,y,u,v,c=grey):
 fig.add_artist(FancyArrowPatch((x/W,1-y/H),(u/W,1-v/H),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=12,color=c,lw=1.5))
def block(x,y,w,head,body,c=blue):
 rect(x,y,w,82,ice if c==blue else mint)
 txt(x+w/2,y+12,head,13,c,True,'center');txt(x+w/2,y+36,body,11,navy,False,'center')
def start(title,sub):
 global fig
 fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
 txt(42,25,'TWIG-VIO     /     OBSERVER',11,teal,True)
 txt(958,25,'17.12.2026    /    '+str(pdf.get_pagecount()+1).zfill(2),10,grey,False,'right')
 txt(41,58,title,24,navy,True);txt(43,103,sub,13,grey)
def end(src):
 rule(42,604,958,604);txt(42,617,src,10,grey,False,mono=True)
 fig.canvas.draw()
 for a in fig.texts:
    bb=a.get_window_extent().transformed(fig.transFigure.inverted())
    if bb.x1>.989 or bb.x0<.011:print('MARGIN',pdf.get_pagecount()+1,a.get_text()[:36],bb.x1)
 pdf.savefig(fig);plt.close(fig)
def part(x,y,title,body):
 txt(x,y,title,15,teal,True);txt(x,y+30,body,13)
def eq(x,y,s,size=17):txt(x,y,'$'+s+'$',size,blue)
def num(x):return ('%.3f'%x).replace('.',',')
a,ok,r,p,c,s=sample();rows=a['rows']
zf=zipfile.ZipFile(root/'tree_frames.zip')
ims=[np.asarray(Image.open(io.BytesIO(zf.read(k)))) for k in sorted(zf.namelist())]
def frames(marks=False):
 for k,im in enumerate(ims):
    x=43+k*310
    ax=fig.add_axes(box(x,150,294,183.75))
    ax.imshow(im,cmap='gray',vmin=0,vmax=255);ax.axis('off')
    if marks:
        idx=(rows[:,0]==k)&ok
        ax.scatter(*rows[idx,2:4].T,s=28,c='#55FFBE',linewidths=.8,edgecolors='#102E42')
    txt(x,345,['34,08 с','34,20 с','34,32 с'][k],12,blue,True)
    txt(x+294,345,['A','B','C'][k],12,grey,True,'right')
def intro():
 start('Как TWIG-VIO оценивает движение робота','На входе — изображения, глубина и инерциальные измерения. На выходе — положение в метрах и ориентация.')
 frames()
 part(43,395,'Что изменилось за 0,24 секунды','На кадрах M3ED Tree Tunnel камера движется вперёд.\nОбъекты у края изображения быстро расходятся.\nПо одним пикселям трудно отделить поворот камеры\nот перемещения и определить пройденный путь.')
 part(530,395,'Как получить расстояние','Глубина задаёт расстояние до объектов. Гироскоп\nпомогает отделить вращение. По оставшемуся\nсмещению точек оцениваем шаг и проверяем его\nпо изменению скорости.')
 rect(41,539,916,42,mint);txt(57,551,'На этих трёх кадрах длина двух шагов после локального уточнения составила 2,001 м. Разберём расчёт на стр. 6.',12,teal,True)
 end('balanced-observer     /     7fca693abf8f     /     M3ED · Tree Tunnel     /     tree_frames.zip')
def diagram():
 start('От измерений к текущей позе','В каждом блоке уточняем свою часть движения. Результат предыдущего блока задаёт начальную оценку для следующего.')
 block(45,155,260,'Изображения','SuperPoint выбирает точки.\nCoTracker3 ищет их в окне.')
 block(369,155,260,'Глубина','Стереопара или карта глубины\nиз RGB-D камеры.')
 block(694,155,260,'Инерциальный модуль IMU','Гироскоп — угловая скорость.\nАкселерометр — удельная сила.',teal)
 arrow(175,238,175,285,blue);rule(499,238,499,250,blue);rule(499,250,255,250,blue);arrow(255,250,255,285,blue)
 rule(824,238,824,265,teal);rule(337,265,824,265,teal);arrow(337,265,337,285,teal);arrow(824,265,824,285,teal);arrow(523,265,523,285,teal)
 block(45,288,337,'1   Граф поз и глубин','Треки, глубина и гироскоп дают\nпервую траекторию и смещение гироскопа.')
 block(416,288,225,'2   Три позы','KLT и гироскоп уточняют\nповороты и длину шага.')
 block(675,288,279,'3   Окно скорости','Оба датчика IMU и шаги за 3 с\nуточняют наклон и скорость.',teal)
 arrow(383,329,414,329);arrow(642,329,673,329)
 rule(815,372,815,406,teal);arrow(815,406,662,406,teal)
 rule(210,372,210,406,blue);arrow(210,406,337,406,blue)
 rect(340,385,319,56,mint);txt(499,401,'4   Перенос поправки на текущую позу',12,teal,True,'center')
 txt(58,451,'Текущая поза из графа',11,blue,True);txt(702,451,'Уточнённая опора из прошлого',11,teal,True)
 part(44,499,'Почему два способа следить за точками','CoTracker3 даёт длинные треки для графа. KLT ищет похожие участки на двух соседних кадрах по яркости.\nОба алгоритма видят одни и те же изображения и могут ошибаться одновременно.')
 end('run_online.py → online_runtime.py → live_packets.py → streaming.py → anchor_stream.py')
def geometry():
 start('Как пиксели превращаются в метры','Сначала рассмотрим одну точку. Камера перемещается боком, сохраняя ориентацию. Объект неподвижен.')
 ax=fig.add_axes(box(54,158,407,258));ax.set_aspect('equal');ax.axis('off')
 for x,col,label in [(0,blue,'Камера A'),(2.4,teal,'Камера B')]:
    ax.plot([x,1.8],[0,4],lw=2,color=col);ax.plot([x,x],[0,4],lw=1,ls='--',color=grid)
    ax.plot([x-.84,x+.84],[1,1],color=col,lw=2)
    px=x+(1.8-x)*.25;ax.scatter([px],[1],color=col,s=42);ax.scatter([x],[0],color=col,s=80,marker='^')
    ax.text(x,-.25,label,color=col,size=12,weight='bold',ha='center')
 ax.scatter(1.8,4,c=navy,s=52);ax.text(1.8,4.27,'Точка на объекте',ha='center',color=navy,size=12)
 ax.annotate('',xy=(2.4,.15),xytext=(0,.15),arrowprops=dict(arrowstyle='<->',color=grey));ax.text(1.2,.27,'шаг B',ha='center',size=11,color=grey)
 ax.plot([-1,-1],[0,4],lw=1.1,color=grey);ax.text(-1.18,2,'Z',size=14,ha='center',color=grey)
 ax.set_xlim(-2,4.2);ax.set_ylim(-.6,4.65)
 txt(500,162,'Боковое смещение камеры',15,teal,True)
 eq(500,206,r'B=Z\,|\Delta u|/f')
 txt(500,259,'Z — глубина вдоль оси камеры, в метрах.\nf — фокусное расстояние в пикселях.\nΔu — смещение проекции по горизонтали.',13)
 txt(500,355,'Например, при Z = 4 м, f = 600 пикселей\nи сдвиге на 30 пикселей получаем шаг 0,20 м.',13,blue,True)
 rule(43,448,957,448)
 part(43,471,'Что меняется при повороте','Поворот сдвигает изображение и при нулевом шаге. Поэтому сначала прогнозируем положение точки с учётом\nповорота, затем сравниваем прогноз с наблюдением. В реализации используем полную 3D-проекцию и много точек.')
 end('Учебный пример     /     packet_scale.py · measure     /     joint_packet.py · _vision')
def graph():
 start('1   Граф связывает кадры наблюдениями одних точек','Поза T задаёт положение и поворот корпуса. Обратная глубина ρ = 1/Z указывает, где на луче находится точка.')
 for i in range(5):
    x=91+133*i
    if i<4:rule(x,310,x+133,310,teal,2.4)
 for k,x in enumerate([190,350,549]):
    for i in [[0,1,2],[1,2,3],[2,3,4]][k]:rule(x,179,91+133*i,310,'#86AEC5',1.3)
    rect(x-26,160,52,37,ice);eq(x-12,166,r'\rho_'+str(k+1),14)
 for i in range(5):
    x=91+133*i;rect(x-25,291,50,37,mint);eq(x-11,297,'T_'+str(i),14)
 txt(687,161,'Линии к точкам',13,blue,True);txt(687,187,'Наблюдения в кадрах\nи доступная глубина.',12)
 txt(687,261,'Связи между позами',13,teal,True);txt(687,287,'Поворот по гироскопу с общим\nсмещением нуля в окне.',12)
 eq(47,367,r'\min_{T,\rho,b_g}\; E_{\rm image+depth}(T,\rho)+E_{\rm gyro}(T,b_g)+E_{\rm prior}(b_g)',17)
 txt(47,429,'Изображение и глубина',13,blue,True);txt(47,457,'Ошибка в пикселях и расхождение\nобратной глубины с измерением.\nГлубина может отсутствовать.',12)
 txt(375,429,'Гироскоп',13,blue,True);txt(375,457,'Угол между поворотом из поз\nи вращением по угловой скорости\nпосле вычитания смещения.',12)
 txt(691,429,'Априорное ограничение',13,blue,True);txt(691,457,'Штраф за отклонение смещения\nнуля от исходной оценки.\nСила зависит от дисперсии.',12)
 txt(46,560,'На обновление графа отводятся две итерации. Акселерометр подключается позже при уточнении наклона и скорости.',11.7,teal,True)
 end('revision_model.py · RevisionModel     /     uncertainty_torch.py     /     подготовленный решатель LEAP и GTSAM')
def uncertainty():
 start('Как трек может ошибиться даже при точной глубине','Трекер выбрал пиксель рядом с настоящей точкой. По этому пикселю камера могла верно измерить расстояние до другого объекта.')
 ax=fig.add_axes(box(60,171,405,201));x=np.linspace(0,100,201);y=1.1-.68/(1+np.exp(-(x-54)/4))
 ax.plot(x,y,color=blue,lw=2.8)
 for u,cn,lab,align in [(46,teal,'Искомая точка','right'),(63,gold,'Оценка трекера','left')]:
    v=np.interp(u,x,y);ax.scatter(u,v,c=cn,s=68,zorder=3);ax.plot([u,u],[.25,v],c=cn,ls='--')
    ax.text(u,v+.12,lab,size=11,ha=align,color=cn,weight='bold')
 ax.set_ylim(.22,1.45);ax.set_xlim(0,100);ax.set_xticks([]);ax.set_yticks([])
 ax.set_xlabel('Координата пикселя',color=grey);ax.set_ylabel('Обратная глубина',color=grey)
 txt(502,162,'Совместная ошибка',15,teal,True)
 eq(502,202,r'e_\rho=\rho_{\rm map}-\hat{\rho}-\nabla\rho^\top e_{uv}',16)
 txt(502,261,'Из ошибки глубины вычитаем часть, которую\nобъясняет смещение в пикселях. Градиент карты\nпоказывает, как быстро меняется глубина рядом\nс точкой. На резкой границе линейная модель\nможет оказаться неточной.',12.6)
 rule(43,424,955,424)
 part(43,447,'Если трекер несколько раз уточнил точку','В графе остаётся последнее наблюдение пары\n«точка — кадр». Разброс уточнений влияет на вес.\nВидимость используется, confidence сети выключен.')
 part(522,447,'Если ошибка всё ещё велика','Функция потерь Стьюдента снижает вес выброса.\nОтдельная проверка движения ослабляет точки,\nкоторые плохо согласуются с основной группой.')
 end('revisions_torch.py     /     revision_model.py · rows     /     uncertainty_torch.py · student_t_torch     /     packet_motion.py')
def packet():
 start('2   Три позы уточняют два шага','Зелёным отмечены исходные точки отобранных пар KLT. Числа ниже относятся ко всем трём кадрам вместе.')
 frames(True)
 arrow(233,404,329,404);arrow(539,404,639,404)
 for x,k,title in [(43,'207','соответствий после KLT'),(354,'104','после проверки геометрии'),(665,'35','для уточнения движения')]:
    txt(x,389,k,24,teal,True);txt(x,429,title,12,navy,True)
 txt(43,465,'Глубина есть в исходном кадре.\nОбратный ход возвращает точку\nс ошибкой меньше 0,5 пикселя.',12)
 txt(354,465,'Параллакс больше 10 пикселей.\nПоперечная ошибка меньше 1,2.\nМножитель шага от 0,3 до 3.',12)
 txt(665,465,'При избытке точек повышаем\nпорог параллакса до значения\n32-й точки, максимум до 20 пикселей.',12)
 txt(43,556,'Параллакс — сдвиг проекции за счёт перемещения камеры. Когда он мал, ошибка даже в один пиксель сильно меняет оценку шага.',11.25,grey)
 end('M3ED · Tree Tunnel     /     packet_scale.py · packet_observer     /     joint_packet.py · _support     /     tree_packet.npz')
def fit():
 start('Как из 35 соответствий получается длина шага','На трёх позах фиксируем первую и ищем десять поправок. Общий множитель длины действует на оба шага.')
 block(45,155,259,'6 параметров','Два малых поворота\nпо трём осям')
 block(368,155,259,'3 параметра','Остаточное смещение\nгироскопа в этом пакете')
 block(691,155,259,'1 параметр','Изменение общего\nмножителя длины',teal)
 txt(44,269,'Сначала считаем взвешенную медиану оценок масштаба по точкам. Затем пять раз уточняем решение, каждый раз\nуменьшая влияние точек с большой ошибкой проекции. Отдельный штраф удерживает поворот близко к гироскопу.',12.5)
 eq(45,343,r'w_i\;\propto\;\frac{a_i}{0{,}7^2+\|e_i\|^2}',18)
 txt(344,342,'e — ошибка в пикселях. Коэффициент a плавно убывает к краям кадра.\nЭто второй уровень взвешивания, уже для коротких треков KLT.',12.5)
 rect(44,426,910,115,mint)
 txt(60,440,'Tree Tunnel   /   34,08–34,32 с',12,teal,True)
 txt(60,471,'(1,06585 − 0,01767) × 1,00146 = 1,04971',17,navy,True)
 txt(60,511,'Медиана, поправка решателя и учёт накопленного дрейфа',10.7,grey)
 txt(592,471,'1,9065 м    →    2,0013 м',17,navy,True)
 txt(592,511,'Длина двух шагов до и после уточнения',10.7,grey)
 txt(45,559,'Это результат локального расчёта. Окно скорости ещё сможет изменить вклад пакета в текущую позу.',11.5,grey)
 end('joint_packet.py · JointStepper.step и _solve     /     python walkthrough.py')
def bias():
 start('Зачем несколько раз оценивать смещение гироскопа','Bias — постоянная или медленно меняющаяся добавка к угловой скорости. Даже при нулевом повороте она накапливает угол.')
 ax=fig.add_axes(box(65,174,372,162));t=np.arange(61);ax.plot(t,.1*t,c=gold,lw=2.7);ax.plot(t,.02*t,c=teal,lw=2.7)
 ax.grid(axis='y',color=grid);ax.set_xlabel('Время, с',color=grey);ax.set_ylabel('Ошибка угла, °',color=grey);ax.tick_params(colors=grey,labelsize=10);ax.set_xlim(0,63);ax.set_ylim(0,6.6)
 ax.text(35,4.7,'0,10°/с',color=gold,weight='bold',size=11);ax.text(38,1.52,'0,02°/с',color=teal,weight='bold',size=11)
 txt(490,162,'Учебный пример',15,teal,True)
 txt(490,202,'Смещение 0,10°/с за минуту даёт 6°. Если вычесть\n0,08°/с, останется 1,2°. На маршруте такая ошибка\nповорачивает последующие шаги.',12.5)
 txt(490,291,'В TWIG нет обязательной стоянки. Поворот по\nгироскопу сверяется с движением точек на кадрах.',12.5,blue,True)
 rule(43,394,958,394)
 txt(44,422,'В графе',14,blue,True);txt(44,454,'Один вектор смещения\nоцениваем вместе с позами\nи глубинами в текущем\nокне графа.',12)
 txt(311,422,'На истории движения',14,blue,True);txt(311,454,'После 25 пригодных блоков оцениваем\nпостоянную часть ошибки отдельно\nот вклада поворота. Повторяем каждые\n10 блоков. Коррекцию курса сверяем с PnP.',12)
 txt(706,422,'В локальном решении',14,blue,True);txt(706,454,'Пакет, фильтр и окно скорости\nучитывают остаточные ошибки.\nИх оценки не перезаписывают\nкалибровку датчика.',12)
 end('motion_bias.py · MotionBias.observe, fit_bias     /     turn_check.py · CheckedTurn     /     streaming.py · CourseStream')
def vertical():
 start('3   Как отличить наклон от разгона','Акселерометр чувствует и опору против тяжести, и разгон. При движении его показания могут отклониться от вертикали.')
 ax=fig.add_axes(box(46,156,380,247));ax.set_aspect('equal');ax.set_xlim(-2,6);ax.set_ylim(-.9,6.15);ax.axis('off')
 for p0,p1,col in [((0,0),(0,5),teal),((0,5),(3,5),gold),((0,0),(3,5),blue)]:
    ax.annotate('',xy=p1,xytext=p0,arrowprops=dict(arrowstyle='-|>',lw=2.8,color=col))
 ax.text(-.22,2.3,'Вверх',color=teal,ha='right',weight='bold',size=12)
 ax.text(1.5,5.3,'Разгон',color=gold,ha='center',weight='bold',size=12)
 ax.text(1.9,2.45,'Измерение\nакселерометра',color=blue,weight='bold',size=12)
 ax.scatter(0,0,color=navy,s=40)
 txt(475,164,'Что известно из камеры',15,teal,True)
 txt(475,203,'По смещению поз оцениваем скорость в начале\nи конце отрезка. Изменение скорости вычитаем\nиз накопленных показаний акселерометра.',12.6)
 eq(475,288,r'\hat{u}\;\propto\;\int_{t_0}^{t_1}R(t) f(t)\,dt-(v_1-v_0)',16)
 txt(475,357,'R переводит измерение f из системы датчика в мир.\nПосле нормировки получаем направление вверх.',12)
 rule(43,412,957,412)
 part(43,434,'Зачем нужна история','На коротком участке шумны оценки скорости.\nНа длинном успевает накопиться ошибка угла.\nПоэтому метод сочетает окна 2, 5 и 8 секунд.')
 part(512,434,'Что добавляет Observer','Фильтр следит за ошибкой наклона и смещениями\nобоих датчиков. В коррекцию идёт только наклон.\nПри сильной вибрации вес фильтра уменьшается.')
 txt(44,565,'Направление вверх определяет крен и тангаж. Поворот вокруг вертикали по акселерометру восстановить нельзя.',11.5,grey)
 end('gyro_tilt.py → gravity_window.py · GravityWindow.advance → tilt_observer.py · TiltObserver.advance')
def speed():
 start('Как связаны длина шага и скорость','В конце каждого пакета добавляем узел в окно длиной 3 секунды. После трёх узлов уже можно уточнять движение совместно.')
 for k in range(5):
    x=62+k*182;rect(x,174,144,61,mint)
    txt(x+72,184,'Пакет '+str(k+1),12,teal,True,'center');eq(x+30,207,r'\theta,\ s,\ \delta v',13)
    if k<4:arrow(x+146,204,x+179,204)
    rule(x+72,237,x+72,260,grey)
 rule(134,260,862,260,grey);rule(498,260,498,277,grey)
 rect(269,278,459,44,ice);txt(499,290,'Общие величины — вертикаль и два смещения IMU',12,blue,True,'center')
 part(43,356,'Семь величин на пакет','Три компоненты поворота θ, поправка длины s\nи три компоненты скорости δv. Увеличение шага\nпри том же времени требует большей скорости.')
 part(518,356,'Откуда берётся вес шага','Из предыдущего решения берём оценку разброса\nповорота и длины. Чем больше разброс, тем легче\nокно скорости пересматривает этот шаг.')
 rect(44,492,908,73,mint)
 txt(61,505,'В примере на Tree Tunnel стандартное отклонение относительной поправки длины равно 1,79%.',12,teal,True)
 txt(61,536,'Это параметр штрафа для всего пакета. Он не задаёт вероятность ошибки отдельной точки или точность всей траектории.',11,navy)
 end('velocity_window.py · _prior → _node → _pair → _solve     /     на схеме показана часть окна')
def publish():
 start('4   Как выдать позу сейчас, пока граф её уточняет','Система хранит текущую траекторию графа и более старую уточнённую опору. Разницу между ними переносим вперёд.')
 ax=fig.add_axes(box(55,151,871,205));ax.set_xlim(-1,15);ax.set_ylim(-.4,4);ax.axis('off')
 xx=np.arange(15)
 y=.4+.015*xx**2/2;z=1.5+.125*xx+.003*xx**2
 ax.plot(xx,y,'-o',color=blue,lw=2,ms=4);ax.plot(xx,z,'--',color=teal,lw=2)
 for k in [0,14]:
    ax.annotate('',xy=(k,z[k]-.04),xytext=(k,y[k]+.04),arrowprops=dict(arrowstyle='-|>',lw=1.6,color=gold))
    ax.scatter(k,z[k],color=teal,s=65)
 ax.text(.25,1.83,'Уточнённая опора',color=teal,weight='bold',size=12);ax.text(13.3,3.78,'Выдаваемая поза',ha='right',color=teal,weight='bold',size=12)
 ax.text(0,.01,'Кадр k − 14',color=blue,weight='bold',size=11);ax.text(14,1.41,'Кадр k',ha='right',color=blue,weight='bold',size=11)
 ax.text(6.6,.18,'Позы графа',color=blue,ha='center',size=12)
 part(43,368,'Опора отстаёт на 14 кадров','На опоре знаем поправку поворота и положения.\nК смещению от неё до текущей позы применяем\nповорот и поправку масштаба за последнюю секунду.\nПрошлые публикации сохраняются.')
 part(526,368,'Задержка измеряется отдельно','На RTX 5060 Ti 95-й процентиль задержки\nподтверждения составил 328–401 мс. Пока идёт\nрасчёт, доступен прогноз по последней скорости\nи гироскопу. Прогноз может ошибаться.')
 txt(44,555,'Замеры с воспроизведением частоты камеры выполнены на шести записях. После начала прогнозов пропущен один прогноз на FoMo зимой.',10.9,grey)
 end('live_packets.py · LiveCallback → anchor_stream.py · Anchor.apply → horizon_scale.py     /     preview_pose.py')
def results():
 start('Что изменилось на двенадцати записях','APE — среднеквадратичная ошибка положения после совмещения с эталоном без изменения масштаба.')
 rows=list(csv.DictReader(open(root/'results.csv')))
 vals=np.array([[float(r[k]) for k in ('before_m','observer_m')] for r in rows])
 gain=100*(1-vals[:,1]/vals[:,0])
 ax=fig.add_axes(box(173,164,361,370));ii=np.arange(len(rows))
 ax.barh(ii,gain,color=teal,height=.58);ax.invert_yaxis()
 ax.set_yticks(ii,[r['name'] for r in rows],fontsize=10.4);ax.set_xlim(0,47);ax.xaxis.set_visible(False)
 for line in ax.spines.values():line.set_visible(False)
 ax.tick_params(length=0,pad=8,colors=navy)
 for i,v in enumerate(gain):ax.text(v+.5,i,('%.2f'%v).replace('.',',')+'%',va='center',color=teal,weight='bold',size=9.6)
 txt(45,143,'Снижение APE относительно Turn-check',12,blue,True)
 part(546,163,'Одинаковый профиль на всех записях','Среднее снижение APE составило 9,92%,\nмедиана — 4,31%. На Grass01 ошибка снизилась\nс 2,46 до 1,49 м, на Garden разница меньше 1 мм.')
 part(546,297,'Что входит в замер','Весь расчёт от кадров до позы на RTX 5060 Ti.\nСкорость 12,25–14,95 кадра/с при входе до 10 Гц.\nПик памяти PyTorch — до 1 113 МиБ.')
 part(546,429,'Что пока ограничивает выводы','Настройки выбирали по этим данным. На UCity\nпоперечная ошибка на отрезках по 10 с выросла\nс 0,29 до 0,59 м. Проверка на Scout впереди.')
 txt(44,564,'На Tree Tunnel выдано 993 позы из 1 027 входных кадров. На Park выданы все 3 900 поз, для 746 есть сопоставленная эталонная позиция.',10.9,grey)
 end('results.csv     /     latency.csv     /     профиль balanced-observer     /     без Continuity')
def math_page():
 start('Приложение   /   Что минимизирует окно скорости','Все повороты здесь малы и выражены в мировых осях. Индексы i и j обозначают соседние пакеты.')
 txt(44,147,'1    Поправка должна согласоваться с точностью предыдущего решения',13,teal,True)
 eq(48,180,r'E_{p,i}=[\theta_i,s_i]^\top C_i^{-1}[\theta_i,s_i]',15)
 txt(426,181,'C — ковариация поворота и длины после пересчёта весов.',12)
 txt(44,233,'2    Скорость соответствует длине и направлению шага',13,teal,True)
 eq(48,265,r'r_{v,i}=\delta v_i+v_i\times\theta_i-v_i s_i',15)
 txt(426,266,'v — смещение за пакет, делённое на его длительность.',12)
 txt(44,319,'3    Разность поворотов согласуется с гироскопом',13,teal,True)
 eq(48,352,r'r_g=\theta_j-\theta_i+R_m b_g\Delta t-\mathrm{Log}(R_i G_i^{-1} G_j R_j^{-1})',15)
 txt(48,390,'G — ориентация от гироскопа. R — ориентация по позам, индекс m обозначает середину интервала.',11.8,grey)
 txt(44,438,'4    Разность скоростей согласуется с удельной силой',13,teal,True)
 eq(48,469,r'r_a=\delta v_j-\delta v_i+\Delta F\times(\theta_i+\theta_j)/2+(u+R_m b_a)\Delta t-\Delta F+(v_j-v_i)',15)
 txt(48,506,'ΔF — разность средних накопленных импульсов, u — вклад вертикали. bₐ и bɡ — смещения датчиков в окне.',11.7,grey)
 txt(44,554,'Решатель минимизирует сумму взвешенных квадратов невязок с ограничениями на смещения. Локальные поправки не меняют калибровку.',10.9,navy,True)
 end('velocity_window.py · _node, _pair, _solve     /     исключение локальных переменных и общая система 9 × 9')
with PdfPages(root/'TWIG-VIO-Observer.pdf',metadata={'Title':'TWIG-VIO · Как устроен Observer'}) as pdf:
 for fun in [intro,diagram,geometry,graph,uncertainty,packet,fit,bias,vertical,speed,publish,results,math_page]:fun()
