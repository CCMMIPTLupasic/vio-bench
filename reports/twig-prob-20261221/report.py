from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#50677b','ytick.color':'#29445b','xtick.labelsize':10,'ytick.labelsize':10})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
names=['Tree Tunnel','Ponds','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
y=np.arange(7)
def t(y,s,size=11.4,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title,tag):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    t(.954,'TWIG-VIO    /    '+tag.upper(),10,green,True)
    t(.954,'21.12.2026',10,gray,x=.832)
    t(.909,title,20.5,navy,True)
    t(.043,'CPU    /    TWIG-VIO    /    KLT    /    ¹ UCity — фрагмент 216–335,88 с',9,gray)
    t(.043,f'{i}    /    4',9,gray,x=.858)
def finish():
    fig.canvas.draw()
    for a in fig.texts:
        bb=a.get_window_extent().transformed(fig.transFigure.inverted())
        assert bb.x1<.955 and bb.y0>.015,(a.get_text(),bb)
    doc.savefig(fig);plt.close(fig)
def h(y,s): t(y,s,13,green,True)
def fmt(v,k=2):return f'{float(v):.{k}f}'.replace('.',',')
def style(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='x',color='#dce6ec')
d=matrix("paths")
def addbar(ax,series,labels,nd=2):
    yy=np.arange(len(labels))
    step=.77/len(series)
    mx=max(max(vals) for vals,_,_ in series)
    for i,(vals,label,c) in enumerate(series):
        pos=yy+step*(i-(len(series)-1)/2)
        ax.barh(pos,vals,height=step*.91,label=label,color=c)
        for yi,v in zip(pos,vals):ax.text(v+mx*.015,yi,fmt(v,nd),va='center',color=c,fontsize=9.6)
    ax.set_yticks(yy,labels);ax.set_xlim(0,mx*1.22);ax.invert_yaxis()
    style(ax);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),frameon=False,ncol=len(series),fontsize=9.5)
def grids(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ec')
from pathlib import Path
C=matrix('means')
def diagram(ax,vals,labs,colors,top,number):
    ax.barh(range(len(vals)),vals,color=colors,height=.58)
    ax.set_yticks(range(len(vals)),labs);ax.set_xlim(0,top);ax.invert_yaxis();style(ax)
    for i,v in enumerate(vals):ax.text(v+top*.02,i,fmt(v,number),color=navy,va='center',fontsize=10)
def value(n,m):return float(C[n,m]['ape'])
with PdfPages('TWIG-transfer.pdf',metadata={'Title':'TWIG-VIO. Как измерения треков влияют на траекторию'}) as doc:
    page(1,'Почему точность траектории почти не меняется','Курс  /  объединение измерений')
    t(.847,'На четырёх записях M3ED новый вес треков снизил ошибку угловой\nскорости KLT на 25%. На семи записях среднее снижение ошибки\nположения составило 0,06%.',11.7,green,True)
    h(.736,'Где уменьшилась ошибка KLT')
    a=[r for r in read('strata') if r['route']=='pooled']
    shares=[(float(r['base_sse'])-float(r['softpoint_sse']))/(float(a[0]['base_sse'])-float(a[0]['softpoint_sse']))*100 for r in a[1:4]]
    ax=fig.add_axes([.067,.623,.866,.068])
    x=0
    for v,c in zip(shares,[green,blue,rust]):
        ax.barh([0],[v],left=x,height=.65,color=c);x+=v
    ax.set_xlim(0,100);ax.set_ylim(-.5,.5);ax.axis('off')
    ax.text(2,0,'92,7% выигрыша при G < 0,1',c='white',va='center',weight='bold',size=11)
    t(.615,'Слабое влияние, 3 260 шагов',10,green,True)
    t(.615,'Среднее, 237',10,blue,True,x=.49);t(.615,'Сильное, 353',10,rust,True,x=.73)
    t(.554,'G — множитель от 0 до 1. Он растёт при быстром повороте и большом боковом\nускорении. Цвета показывают вклад каждой группы в уменьшение суммы квадратов\nошибок на 3 850 шагах. Границы 0,1 и 0,5 использованы только для анализа.',10.6,gray)
    h(.433,'Как поправка попадает в траекторию')
    t(.382,'1    Граф и треки сравниваем с текущей оценкой поворота. Если обе поправки\n      одного знака, берём меньшую по модулю. Иначе записываем ноль.',11)
    t(.292,'2    Сглаживаем поправку за несколько кадров. Чем сильнее разброс измерений,\n      тем меньше влияние визуальной оценки.',11)
    t(.202,'3    Умножаем ограниченную поправку на G и прибавляем к предварительной\n      оценке угловой скорости. Накопленный угол меняет направление шага.',11)
    t(.108,'Расчёт на CPU от сохранённых треков, IMU и поз графа. Сырые кадры повторно не обрабатывали.',9.4,gray)
    finish()
    page(2,'На UCity поправка сработала с задержкой','Эксперимент  /  перекрёсток')
    t(.847,'Изменили веса только на десяти шагах с автомобилем в кадре.\nОшибка поворота по трекам за 1,2 с упала с 1,97° до 0,10°.\nВ это время итоговый курс практически не изменился.',11.7,green,True)
    a=np.load('cache/city.npz');i=np.load('isolate/city.npz')
    time=a['base_t']+a['base_dt']
    delta=np.rad2deg(i['inside_angle'][1:]-a['base_angle'])
    for j,(s,yval,color) in enumerate([('Влияние движения на вес поправки, G',a['base_motion'],blue),('Изменение накопленной поправки курса, °',delta,green)]):
        h(.734-.268*j,s)
        ax=fig.add_axes([.166,.539-.268*j,.736,.143])
        ax.axvspan(310.8,312,color='#ffdfc5');ax.plot(time,yval,lw=2.1,color=color)
        ax.set_xlim(309,322);ax.set_xticks(np.arange(310,323,2));grids(ax)
        if j:ax.set_xlabel('Время записи, с',color=gray,fontsize=10)
    t(.181,'Оранжевая полоса отмечает изменённые кадры. Когда начался поворот,\nсглаженная оценка ещё зависела от них. Разница в курсе достигла 0,0072°.\nЗа весь фрагмент APE снизилась с 1,0104 до 1,0093 м.',10.9)
    t(.092,'Одно разбиение треков, 421. Эпизод выбран по большой исходной ошибке.',9.7,gray)
    finish()
    page(3,'На Sand пропуски меняют картину дрейфа','Проверка  /  Sand')
    t(.847,'До коррекции курса ошибки на шагах с оценкой KLT и без неё\nнакапливались с разными знаками. Подстановка точного угла лишь\nна доступных шагах нарушила эту компенсацию.',11.7,green,True)
    h(.73,'Сумма ошибок поворота вокруг вертикали, °')
    ax=fig.add_axes([.329,.535,.594,.149])
    cov=[r for r in read('coverage') if r['route']=='sand']
    vals=[float(cov[i]['signed'])for i in [1,2,0]]
    ax.barh(range(3),vals,color=[green,rust,gray],height=.62)
    ax.axvline(0,color=gray,lw=.8);ax.set_xlim(-3.17,1.43);ax.invert_yaxis();style(ax)
    ax.set_yticks(range(3),['KLT есть  ·  905 шагов','Пропуски  ·  372 шага','Все 1 277 шагов'])
    for j,v in enumerate(vals):ax.text(v+.05*np.sign(v),j,fmt(v),ha='right'if v<0 else 'left',va='center',size=10.4)
    t(.503,'Это сумма проекций ошибок отдельных шагов. Она показывает направление дрейфа.\nПовороты в пространстве последовательно перемножаются при расчёте поз.',10.15,gray)
    h(.405,'Диагностика с эталонными поворотами  •  APE, м')
    ax=fig.add_axes([.4,.202,.509,.166])
    m=matrix('transfer');q=matrix('oracle')
    diagram(ax,[float(r['ape'])for r in [m['sand','base'],m['sand','perfect'],q['sand','force_gt']]],['Штатный TWIG','Эталон на шагах KLT','Эталон на всех шагах²'],[gray,rust,blue],3.7,3)
    t(.15,'² В обоих опытах с эталоном обошли обычный фильтр курса, сохранив ограничение\nнакопленного угла. В последнем опыте использовали все шаги с эталоном. Это оценка\nчувствительности на разбиении 421. Для работы на роботе эталон недоступен.',10.1,gray)
    finish()
    page(4,'Что дало заполнение пропусков','Сравнение  /  APE')
    t(.847,'На Sand восстановили 314 из 372 пропусков. Фиксировали поправку\nдиспаратности и оценивали только движение камеры. Для расчёта\nтребовали минимум восемь согласованных точек в каждом направлении.',11.35,green,True)
    h(.733,'Ошибка положения на двух записях, м')
    ax=fig.add_axes([.208,.449,.71,.198])
    tags=['continuous','weighted','gyro_gap']
    addbar(ax,[(np.array([value(n,m)for n in ['sand','ponds']]),lab,c)for m,lab,c in zip(tags,['Штатная схема','Веса и резервный KLT','Гироскоп в пропусках'],[gray,green,blue])],['Sand','Ponds'],3)
    t(.41,'В варианте с гироскопом меняли только отсутствующие приращения KLT. Остальная\nчасть алгоритма осталась прежней. На Sand это дало лучший результат из трёх.',10.2,gray)
    h(.328,'Проверка на семи записях')
    t(.281,'Веса и восстановление KLT снизили APE в среднем на 0,27%, гироскоп\nв пропусках — на 0,43%. При 21 повторном старте выигрыш обоих вариантов\nсоставил меньше 0,02%. Штатную схему сохраняем.',10.85)
    t(.165,'APE — среднеквадратичная ошибка положения после совмещения SE(3) без изменения\nмасштаба. Усредняли восемь разбиений на запись, затем относительные изменения\nпо Tree Tunnel, Ponds, Sand, UCity¹, FoMo летом и зимой и Rosario 03. Повторные старты\nс 25%, 50% и 75% каждой записи используют одно разбиение.',9.95,gray)
    finish()
