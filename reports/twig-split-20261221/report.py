from aggregate import *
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
    t(.043,'CPU    /    TWIG strict    /    KLT    /    ¹ UCity — фрагмент 216–335,88 с',9,gray)
    t(.043,f'{i}    /    3',9,gray,x=.858)
def finish():
    fig.canvas.draw()
    for a in fig.texts:
        bb=a.get_window_extent().transformed(fig.transFigure.inverted())
        assert bb.x1<.955 and bb.y0>.015,(a.get_text(),bb)
    doc.savefig(fig);plt.close(fig)
def h(y,s): t(y,s,13,green,True)
def style(ax,xlim):
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(*xlim)
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='x',color='#dce6ec')
    ax.axvline(0,color=gray,lw=.8)
def fmt(v,k=2):return f'{v:.{k}f}'.replace('.',',')
seed=matrix('seeds');ctrl=matrix('controls');base=matrix();frac=matrix('fraction')
x=np.array([col(seed,'both'+str(k)) for k in SEEDS])
u=np.array([col(seed,'visual'+str(k)) for k in SEEDS])
v=np.array([col(frac,'fraction'+str(k)) for k in SEEDS])
with PdfPages('TWIG-split.pdf',metadata={'Title':'TWIG-VIO. Раздельная оценка надёжности треков и IMU'}) as doc:
    page(1,'Когда разброс треков помогает навигации','Раздельные веса')
    t(.842,'На Tree Tunnel и зимней FoMo ошибка положения снизилась при всех\nвосьми разбиениях треков. На Sand она каждый раз росла.',12.1,green,True)
    h(.757,'Изменение APE относительно TWIG strict, %')
    t(.717,'Точка — среднее восьми расчётов. Линия — от минимума до максимума. Левее нуля лучше.',10.6,gray)
    ax=fig.add_axes([.232,.373,.485,.294])
    for i,a in enumerate(x.T):
        c=green if a.max()<0 else (rust if a.min()>0 else gray)
        ax.plot([a.min(),a.max()],[i,i],color=c,lw=2.5)
        ax.scatter(a.mean(),i,color=c,s=62,edgecolor='white',zorder=3)
        ax.text(3.75,i,('+' if a.mean()>0 else '−')+fmt(abs(a.mean()))+'%',color=c,va='center',fontsize=11,fontweight='bold')
        ax.text(5.43,i,f'{sum(a<0)} из 8',color=navy,va='center',fontsize=10)
    style(ax,(-4.75,3.38));ax.set_xticks(np.arange(-4,4))
    t(.697,'Δ APE         Победы',10,gray,True,.745)
    h(.305,'Средний выигрыш составил 0,53%')
    t(.267,'На Tree Tunnel APE снизился с 1,287 до 1,251 м, на зимней FoMo с 0,626 до 0,609 м.\nНа Sand ошибка выросла с 3,179 до 3,251 м. У остальных записей знак изменения\nзависел от того, какие точки оказались в одной группе.',11.1)
    h(.164,'Что проверяли')
    t(.124,'Повторили оптимизацию окна и публикацию поз на сохранённых входах. В каждом\nварианте 8 156 сопоставлений с эталоном. APE измеряли после жёсткого совмещения\nбез подгонки масштаба. Восемь разбиений используют одни и те же семь поездок.',10.7)
    finish()

    page(2,'Как разделили два источника ошибки','Проверка гипотезы')
    h(.841,'Камера')
    t(.802,'На каждом шаге делим треки KLT на четыре группы. По точкам с глубиной в каждой\nгруппе отдельно оцениваем движение камеры без гироскопа. Для двух пар групп\nизмеряем разницу поворотов и перемещений. Больший разброс снижает доверие\nк оценке поворота и длины шага в окне TWIG.',11)
    h(.68,'Гироскоп и акселерометр')
    t(.642,'В непересекающихся тройках отсчётов сравниваем средний по времени отсчёт\nс интерполяцией крайних. Считаем разброс отдельно для каждого датчика. Это\nпоказатель быстрых колебаний, в который попадают вибрации и реальное движение.',11)
    t(.543,r'$w=\mathrm{clip}\!\left(\mathrm{median}_{6\,s}(s_{past})/s_{now},\;0.25,\;4\right)$',14,blue)
    t(.49,'Для каждого сигнала s множитель w меняет вес соответствующего ограничения.\nВ начале записи и при нехватке данных сохраняем исходный вес.',10.6,gray)
    h(.407,'Изменение APE, %')
    ax=fig.add_axes([.232,.155,.673,.187])
    for i,(a,label,c) in enumerate([(u.mean(0),'Только визуальные веса',green),(x.mean(0),'Визуальные веса и IMU',blue)]):
        ax.barh(y+(i-.5)*.37,a,height=.34,color=c,label=label)
    style(ax,(-3.2,2.7));ax.legend(loc='lower left',bbox_to_anchor=(-.055,1.005),frameon=False,ncol=2,fontsize=9.7)
    t(.093,'При адаптации только визуальных весов среднее изменение APE составило −0,55%. Добавление\nвесов IMU помогло в 22 из 56 сравнений. В обеих версиях TWIG использует показания IMU.',9.8,gray)
    finish()

    page(3,'Почему Sand требует отдельной проверки','Диагностика')
    t(.844,'Треки помогают заметить ошибку шага. Из их разброса пока трудно\nпонять, какую поправку к длине шага стоит применить.',12,green,True)
    h(.758,'Медианная ошибка длины шага на Sand, см')
    ax=fig.add_axes([.35,.61,.535,.104])
    D=next(a for a in read('diagnostic') if a['route']=='sand' and a['channel']=='vT' and a['subset']=='moving')
    for i,(key,c) in enumerate([('low',green),('high',rust)]):
        val=float(D[key])*100
        ax.barh(i,val,height=.55,color=c);ax.text(val+.12,i,fmt(val,1),va='center',color=c,fontsize=11,fontweight='bold')
    ax.set_xlim(0,8);ax.set_yticks([0,1],['Малый разброс треков','Большой разброс треков']);ax.invert_yaxis();ax.set_xticks([]);ax.tick_params(length=0,pad=7)
    t(.586,'Сравнили нижнюю и верхнюю четверти относительного разброса при скорости выше\n0,5 м/с. Ошибка измерена на входе окна по перемещению между крайними кадрами.\nВ этом опыте использовали первое разбиение треков.',10.6,gray)
    h(.482,'Что происходит после оптимизации')
    t(.442,'На Sand исходный TWIG недооценивает расстояние между позициями за 10 секунд\nв среднем на 0,763 м. С новыми весами недооценка выросла до 0,786 м. По отдельности\nадаптация веса визуального масштаба дала +2,05% APE, акселерометра +0,55%.',10.8)
    t(.345,'Четырёх групп хватило для 384 из 639 интервалов. Дополнительно обработали ещё\n132 интервала двумя группами. Рост APE усилился с 2,49 до 3,60%. На участках с 80\nи более точками на каждом шаге изменение визуальных весов тоже не помогло.',10.8)
    h(.237,'Дополнительная гипотеза после просмотра результатов')
    t(.197,'Разделили разброс перемещения в метрах на длину шага с плавным ограничением\nоколо нуля. На UCity выиграли в восьми разбиениях из восьми. Среднее изменение\nпо всем записям достигло −0,95%, на Sand осталось +2,10%.',10.9)
    t(.099,'Для следующей проверки стоит разделить систематическое смещение и случайный разброс.\nГруппы могут согласованно ошибаться в масштабе. Базовую конфигурацию оставили прежней.',9.9,gray)
    finish()
