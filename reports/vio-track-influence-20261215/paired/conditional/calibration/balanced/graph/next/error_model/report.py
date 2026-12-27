from angular import *
from score import delta
import style as s
from style import page,txt,grid,end,fmt,red,navy,blue,muted,teal,light,gold,sky,Line2D,PdfPages
s.d=here
a=load('rosario','main')
mat={k:np.load((here if k=='checked' else root)/('rosario-main-'+k+'.npz'))['p'] for k in ['ray','combined','checked']}
col=[red,blue,teal]
def title(ax,t):
    ax.set_title(t,loc='left',size=13,pad=13)
    grid(ax)
def read(file):
    return list(csv.DictReader(open(here/file)))
def legend(ax,**kw):
    ax.legend(frameon=False,fontsize=10,**kw)
def first():
    page(1,'Модель поворота   /   Rosario 03','Коэффициент поворота можно оценить заранее',
         'Коэффициент оценили до разворота. На графиках показан режим с последующим обновлением оценки.')
    ax=s.fig.add_axes([.078,.44,.535,.26])
    title(ax,'Разворот и обратный путь, вид сверху в метрах')
    for k,c,lab in zip(mat,col,['Только bias','Turn','Turn + PnP']):
        t,e,x=delta(a,mat[k])
        u=t>=140
        y=x+e
        ax.plot(*y[u,:2].T,color=c,lw=2.2,label=lab)
        ax.scatter(*y[-1,:2],s=22,color=c)
    ax.plot(*x[u,:2].T,color=navy,lw=1.5,ls='--',label='Эталон')
    ax.set_aspect('equal',adjustable='box')
    ax.set_xticks(np.arange(122,139,4));ax.set_yticks([-3,-2,-1,0,1,2])
    ax.set_ylim(-3.55,2.4)
    legend(ax,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.15),columnspacing=1.2)
    ax=s.fig.add_axes([.694,.428,.24,.28])
    title(ax,'APE, м')
    vals=[float(next(i['ape'] for i in read('../scores.csv') if i['ds']=='rosario' and i['mode']=='main' and i['variant']=='ray'))]+[float(r['ape']) for r in read('rosario-result.csv')[:2]]
    ax.bar(range(3),vals,color=col,width=.65)
    ax.set_ylim(0,.66)
    ax.set_xticks(range(3),['Только bias','Turn','Turn + PnP'],fontsize=10)
    for i,val in enumerate(vals):ax.text(i,val+.02,fmt(val),color=col[i],weight='bold',ha='center')
    txt(.055,.285,'Угол между направлениями движения',14,navy,True)
    txt(.055,.238,'Эталон 179,7°     •     Только bias 169,7°     •     Turn 177,7°     •     Turn + PnP 178,2°',14,teal,True)
    txt(.055,.182,'Направления получены по положениям антенны за 120–140 и 180–187 с. Эталонной ориентации корпуса нет.\nВо всех трёх вариантах одинаковые веса точек. В первом варианте действует только штатная поправка смещения нуля.',11.5,muted)
    end('01-path','Для APE использованы 828 пар из 1 030 опубликованных поз. Одно жёсткое совмещение всей траектории без изменения масштаба.')
def second():
    page(2,'Проверка по времени   /   Rosario 03','Чем быстрее поворот, тем больше расхождение',
        'Сравниваем угловые скорости вокруг оси Y камеры. Коэффициенты для этого теста оценены на первых 100 с.')
    _,t,g,v=map(np.asarray,zip(*segments(a)))
    x=np.degrees(g[:,1]);y=np.degrees((v-g)[:,1])
    ax=s.fig.add_axes([.105,.413,.427,.275])
    title(ax,'Разность скоростей графа и гироскопа, °/с')
    for u,c,lab in [(t<100,sky,'Первые 100 с'),((t>=140)&(t<180),teal,'Разворот')]:
        ax.scatter(x[u],y[u],s=14,c=c,alpha=.8,label=lab)
    lines=[r for r in read('predict.csv') if r['split']=='100']
    for r,c in zip(lines[:2],[red,navy]):
        xx=np.array([-7.,14.])
        ax.plot(xx,np.degrees(float(r['b']))+xx*float(r['k']),color=c,lw=1.7)
    ax.set_xlabel('Скорость по гироскопу, °/с',labelpad=6)
    legend(ax,loc='upper left',ncol=1)
    ax=s.fig.add_axes([.622,.413,.307,.275])
    title(ax,'Средняя абсолютная разность, °/с')
    for i,(tag,c) in enumerate([('Только b',red),('b + kω',navy)]):
        vals=[float(r['mae']) for r in lines[i::2]]
        xx=np.arange(2)+(i-.5)*.37
        ax.bar(xx,vals,width=.34,color=c,label=tag)
        for k,r in zip(xx,vals):ax.text(k,r+.009,fmt(r),ha='center',color=c,weight='bold',fontsize=11)
    ax.set_xticks([0,1],['Граф','PnP']);ax.set_ylim(0,.37)
    legend(ax,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2)
    txt(.055,.272,'ωвиз − ωгиро ≈ b + k · ωгиро',17,navy,True)
    txt(.055,.219,'Смещение b даёт постоянную ошибку скорости. Коэффициент k описывает долю поворота, которая теряется или добавляется.\nНа участке 140–180 с проверили 49 интервалов графа и 72 пакета PnP. Оба расчёта используют данные одной камеры.\nРазность с визуальной оценкой показывает согласованность сигналов. Физическую ошибку гироскопа она не доказывает.',11.7,muted)
    end('02-rates','Для поточного теста с фиксацией k на 100-й секунде APE составила 0,182 м у Turn и 0,176 м у Turn + PnP. Оценка bias продолжала обновляться.')
def third():
    page(3,'Искусственное искажение   /   5 записей','Две визуальные оценки могут ошибиться вместе',
        'В расчёте поправки меняли угловую скорость на ±3% и ±5%. Для каждой ошибки проверили 20 случаев.')
    rows=read('counts.csv')
    ax=s.fig.add_axes([.09,.435,.45,.26])
    title(ax,'Сколько раз включилась поправка из 20')
    for j,(tag,name,c) in enumerate(zip(['turn','checked','axes'],['Turn','Turn + PnP','PnP и две оси'],[blue,teal,gold])):
        xx=np.arange(3)+(j-1)*.25
        v=[sum(int(r[tag])>0 for r in rows if r['case']==case) for case in ['graph','gyro','both_visual']]
        ax.bar(xx,v,width=.22,color=c,label=name)
        for k,r in zip(xx,v):ax.text(k,r+.55,str(r),ha='center',color=c,weight='bold')
    ax.set_xticks(range(3),['Ошибка\nграфа','Ошибка\nгироскопа','Ошибка графа\nи PnP'],fontsize=10)
    ax.set_ylim(0,20);ax.set_yticks(range(0,21,5))
    legend(ax,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.21),columnspacing=1.1)
    txt(.592,.727,'Что меняется при проверке',14,navy,True)
    txt(.592,.664,'PnP отдельно восстанавливает поворот камеры\nпо перемещениям точек и их глубине. Если\nпоправка графа уменьшает расхождение с PnP,\nберём среднее двух коэффициентов.',11.6,muted)
    txt(.592,.492,'Проверка двух осей требует, чтобы расхождение\nпо Y было заметно больше, чем по X, в двух\nпоследовательных оценках. Порог подобран\nпосле разбора ошибки на Park.',11.6,muted)
    txt(.055,.242,'Цена более строгой проверки',14,navy,True)
    txt(.055,.192,'При искажении гироскопа поправка включилась в 13 случаях из 20 вместо 15. При общей ошибке графа и PnP\nсрабатываний столько же. Оба решения используют общие изображения и глубину.',11.5,muted)
    end('03-stress','Один случай — запись и величина искажения со знаком. Считали хотя бы одно включение. Rosario исключена из-за исходной активности поправки.')
def fourth():
    page(4,'Единый профиль   /   CPU','На пяти записях поправка осталась выключенной',
        '100 точек, окно 10 кадров, 4 итерации CoTracker3, 2 итерации графа, опора отстаёт на 14 кадров.')
    ax=s.fig.add_axes([.21,.393,.36,.334])
    rows=[read(n+'-result.csv')[:2] for n in routes]
    labs=['M3ED Tree Tunnel','FoMo зима','FoMo лето','Rosario 03','ROVER Park','ROVER Garden']
    ax.set_yticks(range(6),labs);ax.set_xlim(0,1.8);ax.invert_yaxis()
    ax.set_xticks([0,.5,1.,1.5],['0','0,5','1','1,5'])
    ax.grid(axis='x',color=light);ax.set_axisbelow(True)
    ax.set_title('APE опубликованных поз, м',loc='left',size=13,pad=14)
    for i,c in enumerate([blue,teal]):
        ax.barh(np.arange(6)+(i-.5)*.37,[float(r[i]['ape']) for r in rows],height=.31,color=c,label=['Turn','Turn + PnP'][i])
    for j,r in enumerate(rows):
        v=float(r[1]['ape'])
        ax.text(v+.04,j,fmt(v),va='center',size=10,weight='bold',color=teal)
    legend(ax,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.092))
    txt(.617,.748,'Park при ошибке графа +3%',14,navy,True)
    txt(.617,.686,'Искусственно изменили только сигнал,\nкоторый получает модель поворота.',11.7,muted)
    for j,(label,val,c) in enumerate([('Turn',1.907,blue),('Turn + PnP',1.547,teal),('PnP и две оси',.292,gold)]):
        txt(.617,.582-j*.053,label,12,c,True)
        txt(.932,.582-j*.053,fmt(val)+' м',12,c,True,'right')
    txt(.617,.399,'Без искажения все три варианта дали\n0,292 м на Park. Проверка двух осей\nна Rosario дала 0,177 м.',11.7,muted)
    txt(.055,.242,'Что ещё нужно проверить',14,navy,True)
    txt(.055,.19,'Контроль со 121 точкой подтвердил результат на тех же маршрутах. Следующая проверка требует новой записи с поворотами\nв обе стороны и эталонной ориентацией. Она поможет отделить ошибку измерения угла от ошибки направления движения.',11.7,muted)
    end('04-results','Повторный расчёт по сохранённым выходам графа, трекам с глубиной и данным IMU. Сквозная скорость на GPU для этой версии не измерялась.')
if __name__=='__main__':
    with PdfPages(here/'twig-turn-error.pdf') as pdf:
        s.pdf=pdf
        for render in [first,second,third,fourth]:render()
