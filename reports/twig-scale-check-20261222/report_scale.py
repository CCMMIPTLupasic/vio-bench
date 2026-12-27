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
metrics=read('details');name='strict_signed'
def values(key,frac=0,shift=0):
    return np.array([next(float(r['ape']) for r in metrics if r['route']==n and r['model']==key and float(r['frac'])==frac and float(r['inject'])==shift) for n in ns])
base=values('base');old=values('old');new=values(name)
i=0
pdf=PdfPages('TWIG-scale-check.pdf')
start('МАСШТАБ','Калибровка по распределённым точкам','M3ED  /  15 фрагментов  /  единая конфигурация KLT  /  стереопары 640 × 400')
metric(.065,.82,'−43,0%','относительно базы KLT')
metric(.38,.82,'−8,2%','к предыдущей коррекции')
metric(.71,.82,'14 из 15','лучше базы, один повтор')
tx(.065,.729,'Снижение ошибки позиции относительно базы, %',N,11.3,True)
tx(.065,.692,'●   предыдущий вариант',B,9.3,True);tx(.41,.692,'●   новый вариант',G,9.3,True)
tx(.92,.693,'APE, м',N,9.3,True,ha='right')
g=ax(.255,.239,.549,.432)
for j,n in enumerate(ns):
    x=100*(1-old[j]/base[j]);y=100*(1-new[j]/base[j])
    g.plot([x,y],[j,j],lw=2,color=L)
    g.scatter(x,j,s=36,edgecolor=B,facecolor='white',zorder=3)
    g.scatter(y,j,s=18,color=G,zorder=4)
    g.text(94,j,fmt(new[j]),va='center',ha='right',color=G,weight='bold',fontsize=10)
g.set_xlim(-2,83);g.set_ylim(len(ns)-.5,-.5);g.set_yticks(range(len(ns)),[names[n]for n in ns],fontsize=9.6)
g.set_xticks(np.arange(0,81,20));g.grid(axis='y',visible=False)
note(.182,'Выигрыш в основном связан с длиной пути','После отдельной подгонки масштаба к эталону ошибка формы растёт на 0,5%. В основной APE\nразрешены только поворот и перенос. Результат по записям — геометрическое среднее отношений\nAPE RMSE. Медианное снижение к базе составляет 34,9%.')
tx(.065,.085,'Все записи уже встречались в исследовании. Полный алгоритм с CoTracker3 здесь не проверялся.',S,9)
finish()
start('ДИАГНОСТИКА','Как две машины влияют на масштаб','City Hall Night   /   повторный старт с середины фрагмента   /   кадр 304')
g=ax(.064,.548,.49,.25);g.imshow(plt.imread('frame304.png'),cmap='gray')
pts=np.load('points.npz')
for m,c in [(False,'#60D8EE'),(True,'#FF945A')]:
    xy=pts['xy'][pts['marked']==m]
    g.scatter(*xy.T,s=6,color=c,edgecolor='k',linewidth=.25)
for x,y,u,v in pts['boxes']:g.add_patch(mpl.patches.Rectangle((x,y),u-x,v-y,fill=False,edgecolor='#FF945A',lw=1.35))
g.set_xlim(0,639);g.set_ylim(399,0);g.axis('off')
metric(.60,.782,'66%','треков в двух областях',O)
tx(.60,.7,'В первых десяти тройках 1 239 из\n1 877 направленных соответствий\nначинаются в этих областях.',N,10)
tx(.60,.606,'Разметка нужна только для\nпроверки причины ошибки.',S,9.7)
tx(.066,.502,'Как меняется APE при удалении точек из двух областей, м',N,11.5,True)
labels=['Предыдущий вариант','Случайное удаление¹','Исключить из движения','Исключить из обеих задач','Исключить из калибровки','Новый вариант без разметки']
ms=read('masks')
def masked(m):return float(next(v['ape'] for v in ms if v['where']==m and v['target']=='both'))
q=arr(read('placebo'),'ape')
vs=[values('old',.5)[-1],np.median(q),masked('motion'),masked('both'),masked('cal'),values(name,.5)[-1]]
g=ax(.414,.276,.488,.182)
g.barh(np.arange(len(vs)),vs,color=[O,S,B,B,G,G],height=.62)
g.set_yticks(np.arange(len(vs)),labels,fontsize=9.7);g.set_ylim(5.5,-.5);g.set_xlim(0,15.7);g.grid(axis='y',visible=False)
for j,v in enumerate(vs):g.text(v+.2,j,fmt(v),va='center',weight='bold',fontsize=9.5)
note(.214,'Автоматическая проверка сохраняет базовую оценку','На этом отрезке ни одна из 46 принятых троек не прошла проверку покрытия. Коррекция осталась\nнулевой. Ошибка вернулась к 9,44 м. Прямоугольники включают и фон, поэтому опыт показывает\nвлияние областей, но не доказывает, что всё объясняется движением автомобилей.')
tx(.066,.099,'¹ В каждом из 32 повторов из калибровки случайно удаляли столько же треков в каждой тройке.\nПоказана медиана. Диапазон APE составил 12,68–13,72 м.',S,9.2)
finish()
start('МЕТОД','Что меняется внутри решателя','Поза и калибровка используют разные наборы соответствий. Состояние переносится вперёд.')
note(.815,'1    Для движения сохраняем исходный выбор треков','Как и раньше, проверяем параллакс и поперечную ошибку. Для принятой тройки используем\nпоправку q из прошлого. Обратная глубина точки определяется по стереодиспаратности d,\nфокусному расстоянию f и расстоянию между камерами B.')
tx(.12,.705,r'$\rho_i=(d_i^{raw}+1.5-q)/(fB)$',B,15)
note(.635,'2    Обновляем параметры при достаточном покрытии кадра','Делим изображение на четыре части по главной точке камеры. В каждой нужно хотя бы десять\nначал направленных соответствий KLT. Если условие не выполнено, сохраняется прежняя оценка.\nТочки этой тройки по-прежнему участвуют в оценке движения.')
note(.499,'3    Разрешаем модели уточнять направление переноса','При калибровке раньше менялся один множитель длины шага. Теперь для двух шагов тройки\nоцениваем два вектора переноса в 3D. Их уточняем вместе с поворотами, локальным смещением\nгироскопа, общим сдвигом b и наклоном s. Переносы из этой задачи в траекторию не записываем.')
tx(.12,.391,r'$x_i=(u_i-c_x)/f_x,\qquad d_i^{cal}=d_i^{raw}+1.5-b-sx_i$',B,15)
note(.319,'4    Учитываем отрицательный сдвиг диспаратности','На краях изображения получаем интервал поправок. Обычно берём ближайшее к нулю значение.\nЕсли нижняя граница уверенно отрицательна, берём её. Это асимметричное правило впервые\nповлияло на результат в тестах с искусственным сдвигом.')
tx(.12,.213,r'$h=(1,-\mathrm{sign}(s)\,320/f_x),\qquad q_{min}=b-|s|\,320/f_x$',B,13.2)
tx(.12,.165,r'$q=q_{min}\quad \mathrm{if}\quad q_{min}<-1.96\sqrt{hP h^\mathsf{T}}$',G,13.2)
tx(.064,.111,'P — приближённая ковариация пары (b, s). Пороги 10 и 1,96 эмпирические. Корреляция треков\nне позволяет считать это калиброванным 95%-м интервалом. Для RGB-D формула не проверена.',S,9.3)
finish()
start('ПРОВЕРКА','Зависимость от начала записи и калибровки','Для каждого запуска сбрасываем состояние решателя. Входы KLT и начальная траектория сохранены.')
tx(.065,.808,'Снижение APE относительно базы с тем же стартом, %',N,11.6,True)
g=ax(.113,.574,.79,.193);x=np.arange(4);starts=[0,.25,.5,.75]
for j,(key,label,c) in enumerate([('old','Предыдущий',B),(name,'Новый',G)]):
    yy=[100*(1-np.exp(np.log(values(key,a)/values('base',a)).mean()))for a in starts]
    xx=x+.33*(j-.5)
    g.bar(xx,yy,width=.306,label=label,color=c)
    for u,v in zip(xx,yy):g.text(u,v+1,fmt(v,1),ha='center',color=c,fontsize=9.7,weight='bold')
g.set_ylim(0,57);g.set_xticks(x,['С начала','С 25%','С 50%','С 75%']);g.legend(ncol=2,loc='upper right',frameon=False)
g.grid(axis='x',visible=False)
tx(.067,.524,'Старты с 25% и 75% проверили после фиксации варианта. Из 60 сравнений 52 дали выигрыш,\n6 повторили базу. Два ухудшения на City Hall Day составили 0,94% и 1,06%. Отрезки перекрываются.',N,10)
tx(.066,.442,'Сдвиг диспаратности после отбора KLT   /   APE, м',N,11.5,True)
for j,n in enumerate(['m3ed','long']):
    g=ax(.117+.442*j,.224,.342,.156);idx=ns.index(n)
    for key,c,lab in [('old',B,'Предыдущий'),(name,G,'Новый')]:
        yy=[values(key,0,s)[idx] for s in [-.5,0,.5]]
        g.plot([0,1,2],yy,marker='o',ms=4,c=c,label=lab)
    g.set_xticks([0,1,2],['−0,5 px','0','+0,5 px']);g.set_title(names[n],fontsize=10)
    g.set_ylim(0,14 if j==0 else 8);g.grid(axis='x',visible=False)
    if j==0:g.legend(loc='upper right',frameon=False,fontsize=8)
note(.17,'У Ponds Long коррекция иногда перестаёт обновляться','При сдвиге −0,5 пикселя APE выросла с 3,21 до 7,03 м. Для калибровки подошли лишь 17 из 450\nтроек. На Tree Tunnel при том же сдвиге новый вариант дал 3,27 м против прежних 12,85 м.\nИскусственное изменение входа решателя не моделирует повторный расчёт всей стереогеометрии.')
finish()
pdf.close()
