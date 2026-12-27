from analyze import *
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
with PdfPages('TWIG-pair.pdf',metadata={'Title':'TWIG-VIO. Адаптация весов поворота и скорости'}) as doc:
    page(1,'Менять ли веса по ходу движения?','Ошибка траектории')
    t(.842,'В основной версии оставляем прежние веса. Из семи записей улучшились\nчетыре. Среднее относительное изменение APE составило −0,005%.',12.1,green,True)
    h(.757,'Изменение APE, %')
    t(.717,'Левее нуля — улучшение. Справа указана ошибка в метрах до и после адаптации.',10.6,gray)
    ax=fig.add_axes([.236,.374,.47,.3])
    for i,(v,a,b) in enumerate(zip(attr('rv','pct'),attr('strict'),attr('rv'))):
        c=green if v<0 else rust
        ax.barh(i,v,color=c,height=.56)
        ax.text(v+(.09 if v>0 else -.09),i,('+' if v>0 else '−')+fmt(abs(v)),ha='left' if v>0 else 'right',va='center',color=c,fontsize=10,fontweight='bold')
        ax.text(4.85,i,fmt(a,4)+' → '+fmt(b,4),va='center',fontsize=10.4,color=navy)
    style(ax,(-3.9,4.35));ax.set_xticks([-3,-2,-1,0,1,2,3,4])
    h(.305,'Где сократилась ошибка')
    t(.267,'На Ponds выиграли 9,8 см по APE, но 95-й процентиль ошибки вырос с 6,283 до\n6,302 м. На зимней FoMo улучшились оба показателя. На Sand потеряли 3,8 см.\nНа летней FoMo рост на 3,21% соответствует 6,9 мм.')
    h(.166,'Что пересчитывали')
    t(.126,'На одном наборе сохранённых входов повторили оптимизацию трёхсекундного окна\nи публикацию поз. Для каждого варианта — 8 156 совпадений по времени с эталоном.\nAPE — среднеквадратичная ошибка положения после совмещения без смены масштаба.',10.6)
    finish()

    page(2,'Меняется ли точность именно из-за времени?','Контрольные опыты')
    t(.844,'На Ponds и зимней FoMo почти тот же результат дают постоянные веса.\nНа Rosario важно, когда именно меняется вес.',12.1,green,True)
    h(.764,'Изменение APE относительно TWIG strict, %')
    ax=fig.add_axes([.235,.393,.656,.283])
    ax.barh(y-.18,attr('rv','pct'),.33,color=green,label='Адаптация')
    ax.barh(y+.18,attr('matched','pct'),.33,color='#8da0b4',label='Средний вес записи')
    shift=np.array([100*(shifts(n)/base-1) for n,base in zip(ROUTES,attr('strict'))])
    ax.scatter(shift.flatten(),np.repeat(y,10),s=16,color=rust,edgecolors='white',linewidth=.45,zorder=3,label='Сдвиг по времени')
    style(ax,(-3.45,4.67));ax.legend(loc='lower left',bbox_to_anchor=(-.17,1.016),frameon=False,ncol=3,fontsize=9.6)
    h(.322,'Как отделили средний уровень доверия от момента коррекции')
    t(.283,'Для каждой записи заменили переменные веса их средними по завершённым блокам.\nЗатем в десяти отдельных опытах циклически сдвинули исходные веса, сохранив\nих распределение. Оба контроля требуют доступа ко всей записи.',11)
    t(.19,'На Rosario адаптация дала 0,1754 м против 0,1820 м со средним весом и 0,1785–\n0,1834 м при сдвигах. При этом исходный TWIG уже давал 0,1760 м. На UCity и летней\nFoMo модель обошла все сдвиги, но проиграла исходному TWIG.',11)
    t(.091,'Локальная проверка дала улучшение на 31 из 50 отрезков по 20 с. Каждый отрезок совмещали\nотдельно. Они принадлежат тем же поездкам и не служат независимой проверкой переноса.',9.8,gray)
    finish()

    page(3,'Что модель смогла предсказать','Механизм и ограничения')
    t(.84,'На всех семи записях модель лучше описывает расхождения в следующем\nблоке. Главный вклад в изменение траектории вносит вес скорости.',12,green,True)
    h(.759,'Изменение APE при раздельной адаптации, %')
    ax=fig.add_axes([.235,.477,.66,.201])
    for i,(m,label,col) in enumerate([('r','Только поворот',blue),('v','Только скорость',green)]):
        ax.barh(y+(i-.5)*.37,attr(m,'pct'),height=.34,color=col,label=label)
    style(ax,(-3.,3.));ax.legend(loc='lower left',bbox_to_anchor=(-.025,1.005),frameon=False,ncol=2,fontsize=9.8)
    h(.407,'Как учитывали неопределённость позы')
    t(.369,'Каждые 0,6–0,8 с уточняли две дисперсии. Внутри незавершённого блока использовали\nтолько доступные пары. При оценке шума добавляли к квадрату остатка проекцию\nковариации поз, скорости, масштаба, вертикали и смещений нуля на невязку.',10.9)
    t(.28,r'$\mathbb{E}[rr^T]=r(\hat x)r(\hat x)^T+JPJ^T,\qquad w=\exp(-\ell),\quad 0.25\leq w\leq 4$',13,blue,x=.085)
    t(.223,'На летней и зимней FoMo вес скорости достигал максимума в 51% и 58% обновлений.\nПри сходном росте доверия траектории изменились в разные стороны. Если учитывать\nтолько остатки, среднее изменение APE ухудшается до +0,63%.',10.9)
    t(.127,'Для проверки прогноза брали вес из предыдущего блока до подгонки нового. Средняя потеря\n−log p снизилась на 0,068–0,182 на компоненту. Оценка условна на входах окна, где уже\nиспользован гироскоп. Физический шум отдельного датчика по ней определить нельзя.',10,gray)
    finish()
