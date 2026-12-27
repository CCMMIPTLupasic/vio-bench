import csv
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import style as s
from style import fmt,navy,blue,teal,muted,light,gold,txt,plt,PdfPages
def read(n):
    with open(n+'.csv') as f:return list(csv.DictReader(f))
def page(i,section,title,sub):
    s.page(i,section,title,sub)
    s.fig.texts[1].set_text('17.12.2026     /     %02d   из   04'%i)
def end(note):
    s.fig.add_artist(Line2D([.055,.946],[.092,.092],transform=s.fig.transFigure,color=light,lw=1))
    txt(.055,.067,note,10,muted)
    pdf.savefig(s.fig)
    plt.close(s.fig)
def vals(v):
    def m(label,k):
        return float(next(r['ape'] for r in read('lengths') if r['variant']==v and r['orientation']==label and int(r['block'])==k))
    return [m('TWIG',0),float(next(r['ape'] for r in read('oracle') if r['variant']==v and r['orientation']=='yaw')),m('TWIG',8),m('tilt',0),m('tilt',8),m('full',8)]
def legend(colors,labels,y):
    s.fig.legend(handles=[Line2D([],[],color=c,lw=5,label=t) for c,t in zip(colors,labels)],loc='center',bbox_to_anchor=(.5,y),frameon=False,ncol=len(labels),fontsize=12)
def first():
    page(1,'Приоритеты исследования  /  M3ED Tree Tunnel','Где TWIG теряет точность','Сначала стоит проверить оценку наклона и длины перемещения. Вместе они заметно влияют на ошибку траектории.')
    txt(.055,.738,'APE, м   /   меньше — лучше',13,navy,True)
    legend([teal,blue],['100 точек','121 точка'],.72)
    ax=s.fig.add_axes([.321,.243,.609,.425])
    x=np.arange(6)
    ax.set_yticks(x,['Исходный TWIG','Только курс','Только длина перемещения','Только наклон','Наклон и длина перемещения','Вся ориентация и длина'],fontsize=12)
    for j,v in enumerate(['main','wide']):
        y=x+(j-.5)*.352;values=vals(v);c=[teal,blue][j]
        ax.barh(y,values,height=.31,color=c)
        for a,b in zip(y,values):ax.text(b+.02,a,fmt(b),color=c,ha='left',va='center',size=10.4,weight='bold')
    ax.set_xlim(0,1.71);ax.invert_yaxis();ax.set_xticks([])
    txt(.055,.204,'Только первая строка показывает результат работающего алгоритма.',13,teal,True)
    txt(.055,.158,'В остальных строках после прогона подставлены эталонные данные. Так можно оценить вклад каждого источника ошибки.',11.4,muted)
    end('APE — среднеквадратичная ошибка положения после совмещения без подбора масштаба. Длину перемещения корректировали раз в 8 кадров.')
def second():
    page(2,'Диагностика  /  шесть записей','Как меняется характер ошибки от маршрута к маршруту','Сравниваем вектор перемещения за 10 секунд с эталоном. Каждый график показывает три составляющие ошибки в метрах.')
    cols=[navy,blue,teal]
    legend(cols,['Вдоль движения','Вбок по горизонтали','Вверх или вниз поперёк пути'],.718)
    rows=[r for r in read('components') if r['variant']=='main' and r['seconds']=='10']
    for i,(r,name) in enumerate(zip(rows,['M3ED Tree Tunnel','FoMo зима','FoMo лето','Rosario 03','ROVER Park','ROVER Garden'])):
        ax=s.fig.add_axes([.062+.302*(i%3),.454-.238*(i//3),.265,.151])
        vals=[float(r[k]) for k in ('along','lateral','elevation')]
        top=max(vals)
        ax.bar(range(3),vals,color=cols,width=.72)
        for j,y in enumerate(vals):ax.text(j,y+.035*top,fmt(y),ha='center',color=cols[j],fontsize=11.2,weight='bold')
        ax.set_xlim(-.52,2.52);ax.set_ylim(0,1.28*top);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(name,fontsize=12.4,pad=6)
    txt(.055,.164,'На M3ED и Park особенно важно проверить наклон. На зимнем FoMo сопоставимы ошибки вдоль пути и вбок.',12,navy,True)
    end('100 точек. Шкала своя для каждой записи. Показаны среднеквадратичные значения для участков с перемещением более 0,5 м.')
def box(x,y,w,h,title,detail,accent=False):
    fc=teal if accent else '#eef4f7'
    s.fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.005,rounding_size=0.016',fc=fc,ec='none',transform=s.fig.transFigure,zorder=0))
    txt(x+w/2,y+h-.024,title,13,'white' if accent else navy,True,'center')
    txt(x+w/2,y+h-.066,detail,11,'white' if accent else muted,False,'center')
def arrow(x1,y1,x2,y2):
    s.fig.add_artist(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,color=blue,lw=1.5,transform=s.fig.transFigure))
def third():
    page(3,'Предлагаемая модель  /  направления 1 и 2','Как связать наклон, скорость и длину шага','В окне из нескольких кадров можно одновременно уточнять положение, ориентацию, скорость и смещения нуля датчиков.')
    box(.058,.632,.242,.112,'Камера','Треки и глубина точек')
    box(.058,.487,.242,.112,'Инерциальные датчики','Вращение и удельная сила')
    box(.37,.552,.266,.128,'Совместная оптимизация','Согласование оценок движения',True)
    box(.708,.552,.23,.128,'Выход','Поза, скорость и смещения')
    arrow(.308,.69,.36,.63);arrow(.308,.544,.36,.595);arrow(.643,.615,.699,.615)
    for x,label,formula,body in [
        (.055,'1   Уточнить вертикаль',r'$\mathbf{g}\approx\mathbf{a}_{vis}-R(\mathbf{f}_m-\mathbf{b}_a)$',
         'При разгоне акселерометр чувствует и движение,\nи гравитацию. Оценка ускорения по соседним\nпозам поможет разделить эти вклады.\n\nПроверка — уменьшается ли ошибка наклона\nпри изменении скорости на M3ED и Park.'),
        (.535,'2   Согласовать соседние шаги',r'$\mathbf{v}_{i+1}\approx\mathbf{v}_i+[R_i(\mathbf{f}_{m,i}-\mathbf{b}_a)+\mathbf{g}]\,\Delta t$',
         'Если визуальная оценка длины шага резко\nменяется, проверяем, согласуется ли изменение\nскорости с показаниями акселерометра.\n\nПроверка — снижаются ли APE и ошибка длины\nперемещения на тех же временных интервалах.')]:
        txt(x,.421,label,14,navy,True)
        txt(x,.36,formula,15,teal)
        txt(x,.296,body,11.3,muted)
    end('R переводит векторы из системы датчика в мировую. fₘ — удельная сила, bₐ — смещение акселерометра, g — ускорение свободного падения.')
def fourth():
    page(4,'Гипотезы  /  направления 3–5','Что проверить после совместной оценки движения','Каждое дополнение стоит проверять отдельно на одной конфигурации и одинаковых временных метках.')
    for y,head,formula,body in [
        (.722,'3   Уверенность в позе',r'$\Sigma_{pose}\approx H_{pose}^{-1}$',
         'По геометрии треков оценить, какие компоненты позы определены\nточно. При слабой оценке наклона увеличить роль инерциальных\nизмерений. Сверить прогноз неопределённости с реальной ошибкой.'),
        (.534,'4   Локальная 3D-карта','Несколько секунд истории',
         'Сопоставить точки с поверхностями, видимыми в нескольких кадрах.\nПроверить, помогает ли геометрия сцены уточнять глубину и наклон.\nИзмерить, сколько памяти и времени требует обновление карты.'),
        (.346,'5   Кинематика Scout',r'$E_{lat}=(v_y^{body}/\sigma_{lat})^2$',
         'На прямых участках мягко ограничить боковую скорость робота.\nПри повороте и проскальзывании ослаблять ограничение. Отдельно\nпроверить пользу колёсной одометрии для восстановления масштаба.')]:
        txt(.055,y,head,14,navy,True)
        txt(.055,y-.054,formula,13,teal)
        txt(.405,y,body,11.6,muted)
        s.fig.add_artist(Line2D([.055,.94],[y-.134,y-.134],color=light,lw=1,transform=s.fig.transFigure))
    txt(.055,.166,'Критерии выбора — APE на шести записях, ошибка на отдельных манёврах и скорость обработки с трекингом.',11.7,navy,True)
    end('Для Scout дополнительно нужны повороты в обе стороны на разных скоростях и независимое измерение угла поворота.')
with PdfPages('TWIG-VIO-directions.pdf',metadata={'Title':'TWIG-VIO • Направления исследования'}) as pdf:
    for render in [first,second,third,fourth]:render()
