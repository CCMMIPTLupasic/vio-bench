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
    t(.043,f'{i}    /    5',9,gray,x=.858)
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
d=matrix('comparison')
with PdfPages('TWIG-posterior.pdf',metadata={'Title':'TWIG-VIO. Байесовская оценка поправки к длине шага'}) as doc:
    page(1,'Фильтр масштаба улучшил APE на 9,63%','Проверка на семи записях')
    t(.847,'Предыдущий вариант с медианой за 10 секунд давал 6,32% выигрыша.\nОба сравнения проведены относительно исходного TWIG strict.',12.2,green,True)
    h(.767,'Изменение APE, %')
    t(.725,'Левее нуля — улучшение. Справа указаны ошибки исходного TWIG и нового варианта в метрах.',10.5,gray)
    ax=fig.add_axes([.232,.373,.485,.294])
    for i,(p,a,b) in enumerate(zip(col(d,'auto'),col(d,'auto','base'),col(d,'auto','ape'))):
        c=green if p<0 else rust
        ax.barh(i,p,color=c,height=.56)
        ax.text(p+(.42 if p>0 else -.42),i,('+' if p>0 else '−')+fmt(abs(p)),ha='left' if p>0 else 'right',va='center',color=c,fontsize=10,fontweight='bold')
        ax.text(6.6,i,fmt(a,4)+' → '+fmt(b,4),va='center',fontsize=10.4,color=navy)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(-30,5);style(ax)
    ax.axvline(0,color=gray,lw=.8);ax.set_xticks([-25,-20,-15,-10,-5,0])
    h(.305,'Где преимущество устойчиво')
    t(.267,'На всех четырёх записях M3ED и зимней FoMo новый вариант обошёл исходный TWIG\nпри каждом из восьми разбиений треков. Относительно медианы выигрыш заметен\nна Sand, Ponds и UCity. На зимней FoMo потеряли около 1,5 мм.',11)
    h(.164,'Как считали')
    t(.127,'В каждом варианте 8 156 совпадений по времени с эталоном. APE — среднеквадратичная\nошибка положения после жёсткого совмещения без изменения масштаба. Усредняли\nпроценты по семи записям с равным весом. Повторы используют те же поездки.',10.6)
    finish()

    page(2,'Как фильтр выбирает скорость адаптации','Модель')
    t(.846,'На каждом шаге храним распределение возможных поправок к длине.\nМежду измерениями учитываем возможное изменение поправки.',11.9,green,True)
    h(.76,'1    Прогноз')
    t(.715,r'$b_k = b_{k-1} + q\sqrt{\Delta t}\,\xi_k,\qquad \xi_k\sim\mathcal{N}(0,1)$',14,blue)
    t(.66,'Если b = 0,03, предлагается удлинить шаг на 3%. Параметр q задаёт, насколько быстро\nэта поправка может изменяться. Перед приходом первого измерения среднее равно\nнулю, стандартное отклонение — 5%.',11.1)
    h(.557,'2    Обновление по наблюдаемому движению точек')
    t(.512,r'$p_k(b\mid q)\ \propto\ p^-_k(b\mid q)\ t_4(y_k\mid b,\sigma_k),\quad \sigma_k^2=\hat\sigma_{k}^{2}+0.01^2$',13.3,blue)
    t(.452,'Из разницы в движении ближних и дальних точек получаем оценку поправки y.\nЕё разброс учитывает геометрию точек и чувствительность к удалению одного\nнаправления трекинга. Распределение Стьюдента ослабляет влияние выбросов.',11.1)
    h(.349,'3    Усреднение моделей')
    t(.304,r'$w_{k,q}\ \propto\ w_{k-1,q}\int p^-_k(b\mid q)\ t_4(y_k\mid b,\sigma_k)\,db$',13.3,blue)
    t(.244,'Пять фильтров с q от 0 до 0,02 стартуют с одинаковыми весами. Выше вес той\nмодели, которая лучше предсказала новое наблюдение до его обработки. Эталон\nв выборе весов не участвует.',11.1)
    t(.146,'Медиану за 10 секунд убрали только для дополнительной оценки. В базовой стереокоррекции\nостались своя история, приоритет её знака и ограничение ±20%. Поправку по-прежнему проверяем\nпо согласованности изменения визуальной скорости с интегралом ускорения.',10.1,gray)
    finish()

    page(3,'На Sand сократились и крупные ошибки','Динамика')
    t(.846,'По восьми разбиениям 95-й процентиль ошибки снизился с 4,91 до 4,05 м\nотносительно прежней версии. У исходного TWIG он составлял 4,56 м.',12,green,True)
    h(.766,'Ошибка положения на Sand, м')
    f=np.load('paths/sand-aligned.npz')
    ax=fig.add_axes([.115,.487,.785,.21])
    for m,c,label in [('strict','#8394a6','Исходный TWIG'),('previous',rust,'Медиана за 10 с'),('auto',green,'Пять фильтров')]:
        ax.plot(f['t'],f[m+'_err'],lw=1.6,label=label,color=c)
    ax.set_xlim(0,f['t'][-1]);ax.set_ylim(0,6);ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#dce6ec');ax.set_axisbelow(True)
    ax.legend(loc='lower left',bbox_to_anchor=(-.04,1.005),frameon=False,ncol=3,fontsize=9.6)
    t(.448,'Время от первого совпадения с эталоном, с. Показано одно разбиение треков.',10,gray)
    h(.385,'Насколько важна модель изменения масштаба')
    tags=['previous','dynamic_mean','dynamic_full','auto','wide']
    lab=['Медиана за 10 с','Один фильтр','С общей ошибкой окна','Пять фильтров','Семь фильтров']
    ax=fig.add_axes([.395,.153,.492,.166])
    for i,(tag,label) in enumerate(zip(tags,lab)):
        val=-col(d,tag).mean()
        c=green if tag=='auto' else gray if i==0 else blue
        ax.barh(i,val,color=c,height=.62)
        ax.text(val+.16,i,fmt(val)+'%',fontsize=10,color=c,fontweight='bold',va='center')
    ax.invert_yaxis();ax.set_xlim(0,11.8);ax.set_yticks(range(5),lab);ax.set_xticks([]);ax.tick_params(length=0,pad=7)
    t(.35,'Снижение APE относительно TWIG strict в среднем по семи записям',10.3,gray)
    t(.123,'Один фильтр использует q = 0,005. В следующем варианте общая ошибка масштаба связывает\nсоседние шаги. Добавление q = 0,04 и 0,08 к пяти моделям ухудшило результат на Sand\nс 2,53 до 2,89 м. Допустимый диапазон по-прежнему важен.',10,gray)
    finish()

    page(4,'Где модель пока ошибается','Проверки')
    h(.837,'Случайный шум глубины похож на сдвиг масштаба')
    t(.793,'Во второй половине каждой записи меняли вход дополнительного фильтра. Спустя\n10 секунд начали сравнивать внутреннюю оценку масштаба\nс исходной. Ниже — медиана по записям до объединения со стерео и IMU.',11.1)
    h(.69,'Изменение оценки поправки, %')
    ax=fig.add_axes([.37,.479,.525,.169])
    for i,(tag,label) in enumerate([('short','Шаг короче на 5%'),('long','Шаг длиннее на 5%'),('depth+','Сдвиг +0,5 пикселя'),('white','Шум 0,5 пикселя')]):
        r=[v for v in read('stress') if v['kind']==tag and v['model']=='auto']
        val=np.median([float(v['median']) for v in r])*100
        c=rust if i==3 else blue
        ax.barh(i,val,color=c,height=.54)
        ax.text(val+(.2 if val>0 else -.2),i,('+' if val>0 else '−')+fmt(abs(val)),ha='left' if val>0 else 'right',va='center',fontsize=10.1,color=c,fontweight='bold')
    ax.set_yticks(range(4),['Шаг короче на 5%','Шаг длиннее на 5%','Сдвиг +0,5 пикселя','Шум 0,5 пикселя'])
    ax.invert_yaxis();ax.set_xlim(-9.8,8.2);ax.set_xticks([]);ax.axvline(0,color=gray,lw=.8);ax.tick_params(length=0,pad=6)
    t(.442,'Для первых двух опытов ожидаются +5,26 и −4,76%. Шум диспаратности с нулевым\nсредним вызвал ложную поправку −6,79%. Фильтр наследует смещение входной\nрегрессии. Сглаживание во времени эту причину не устраняет.',11.1)
    h(.333,'При старте внутри записи')
    t(.292,'Сбросили память окна и стерео на 25%, 50% и 75% записи. Пять фильтров выиграли\nу исходного TWIG в 17 из 21 сравнения. Все четыре проигрыша пришлись на старт\nв последней четверти M3ED. Максимальный рост APE составил 6,64%.',11)
    h(.185,'Что оставили без изменений')
    t(.144,'Замена проверки IMU одной лишь проверкой знака увеличила APE на Tree Tunnel на 20%\nи на летней FoMo на 15% при первом разбиении. Сохранили исходную проверку. Параметры\nисследовали на знакомых записях. Для вывода о переносе нужны новые поездки.',10.5)
    finish()

    page(5,'Sand. Откуда взялась ошибка на развороте','Проверка роли треков')
    t(.847,'С 66,96 до 87,00 с машина повернула суммарно на 486,1°. За 167 шагов\nTWIG с новым фильтром недобрал 0,53°. На графе был избыток 0,67°.',11.8,green,True)
    h(.764,'Что изменилось при удалении точек')
    t(.72,'KLT сопоставляет точки между соседними кадрами через 0,12 с. По очереди исключили\n36 910 соответствий из пригодных пар. Самое сильное изменение оценки одного шага\nсоставило 0,077°. В этом случае вместо потерянной пары использовали гироскоп.',10.7)
    t(.62,'Отклонение оценки KLT с опорой на гироскоп от эталона за весь разворот, °',10.6,gray)
    ax=fig.add_axes([.417,.444,.46,.142])
    ctrl=read('sand-control')
    for i,k in enumerate(['base','random25','long25']):
        u=np.array([float(v[k]) for v in ctrl]);v=np.median(u)
        c=green if i==2 else blue
        ax.barh(i,v,color=c,height=.56)
        ax.text(v+.06,i,'+'+fmt(v)+'°',va='center',color=c,fontsize=10.4,fontweight='bold')
    ax.invert_yaxis();ax.set_yticks(range(3),['Все точки','Без случайных 25%','Без 25% наибольших смещений'])
    ax.tick_params(length=0,pad=6);ax.set_xticks([]);ax.set_xlim(0,3.2)
    t(.412,'Медианы 16 повторов. В каждом сравнивали варианты на одних и тех же 137–138 шагах.\nНа остальных шагах все варианты использовали гироскоп. Длина смещения измерена в пикселях.',9.8,gray)
    h(.329,'Как это отразилось на всей траектории')
    t(.286,'В TWIG граф и KLT должны предложить поправку одного знака. Берём меньшую из двух\nи ограничиваем её вес. После удаления крупных смещений меняется эта поправка,\nа число шагов с двумя оценками KLT снижается со 156 до 138.',10.7)
    t(.187,'В одном разбиении APE выросла с 2,54 до 2,69 м. Если при потере пары возвращать\nисходные точки, получается 2,67 м. При отключении дополнительной коррекции курса\nна всём развороте ошибка выросла до 3,21 м.',10.7,green,True)
    t(.088,'Изменяли только вход коррекции курса. Граф, оценки масштаба и веса треков в окне зафиксированы.',9.5,gray)
    finish()
