import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import csv
def read(n):
    with open(n+'.csv') as f:return list(csv.DictReader(f))
A={(r['route'],r['model']):float(r['ape']) for r in read('results')}
routes=['m3ed','ponds','sand','city']
names=['Tree Tunnel','Ponds Short','Sand','UCity¹']
navy='#172f46';green='#00776a';blue='#376eae';orange='#b45228';gray='#536879'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'xtick.labelsize':10,'ytick.labelsize':10,'axes.labelcolor':gray})
def fmt(x,d=3):return f'{x:.{d}f}'.replace('.',',')
def text(y,s,size=11.6,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    text(.956,'TWIG-VIO    /    ПАМЯТЬ ОШИБКИ МАСШТАБА                                          21 ДЕКАБРЯ 2026',10,green,True)
    text(.914,title,22,navy,True)
    text(.044,'CPU   /   KLT   /   7 записей   /   8 156 соответствий с эталоном',9,gray)
    text(.044,f'{i}    /    3',9,gray,x=.858)
def finish():
    doc.savefig(fig);plt.close(fig)
def style(ax):
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True);ax.grid(axis='y',color='#dfe6ea')
with PdfPages('TWIG-scale-memory.pdf') as doc:
    page(1,'В чём хранить ошибку шага')
    text(.852,'На Ponds и UCity обе модели уменьшили ошибку траектории. Для Ponds\nпочти весь выигрыш дал сам фильтр. На UCity помог пересчёт поправки\nпо глубинам текущей сцены.',12.2,green,True)
    text(.753,'APE на записях M3ED, м    /    меньше лучше',13,navy,True)
    ax=fig.add_axes([.211,.319,.69,.36]);y=np.arange(4)
    for j,(key,label,col) in enumerate([('base','Текущий метод',gray),('depth_scale_kf','1. Масштаб',blue),('depth_beta_kf','2. Диспаратность',green)]):
        a=[A[n,key] for n in routes];yy=y+(j-1)*.216
        ax.barh(yy,a,height=.181,color=col,label=label)
        for yi,xi in zip(yy,a):ax.text(xi+.04,yi,fmt(xi),color=col,va='center',fontsize=9.4)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,4.46);ax.set_xticks(range(5))
    ax.tick_params(length=0,pad=6);ax.grid(axis='x',color='#dfe6ea');ax.set_axisbelow(True)
    ax.legend(loc='lower left',bbox_to_anchor=(-.06,1.005),frameon=False,ncol=3,fontsize=10)
    text(.26,'Проверка с другим стартом',13,green,True)
    text(.222,'На UCity при старте с 0, 25, 50 и 75% записи вариант 2 снизил APE на 3,7%,\n6,5%, 18,6% и 1,6%. На последней четверти Ponds стало хуже на 0,3%.\nОбнуляли память оценки масштаба и окно скоростей. Треки и повороты\nоставались прежними, поэтому эти отрезки не независимы.',11.4)
    text(.111,'¹ Фрагмент UCity 216–335,88 с. Совмещение с эталоном без масштабирования. На FoMo летом\nи зимой, а также на Rosario 03 все три варианта дали 0,216, 0,626 и 0,176 м соответственно.',9.8,gray)
    finish()
    page(2,'Два варианта одного фильтра')
    text(.85,'Проверяем, подтверждают ли изменения скорости поправку от стерео.\nУ текущего метода две памяти. За 10 с стереомодуль собирает поправку\nв пикселях. По более длинной истории движений проверяем её знак.',11.8)
    text(.746,'1    Запоминаем относительную ошибку длины',13,blue,True)
    text(.693,r'$x_t=s_t,\quad H_t=1,\quad Q_t=q^2\Delta t+(\sigma_\beta\,\Delta h_t)^2$',16)
    text(.627,'Чувствительность h показывает, как меняется длина шага при поправке\nдиспаратности на один пиксель. При изменении h увеличиваем неопределённость\nпрогноза Q. Фильтр быстрее реагирует на следующие измерения.',11.2)
    text(.519,'2    Запоминаем остаточную поправку к диспаратности',13,green,True)
    text(.47,r'$x_t=\beta_t,\quad H_t=-h_t,\quad Q_t=(q/h_0)^2\Delta t$',16)
    text(.412,'Состояние измеряется в пикселях. Из одной поправки получаем разные\nмасштабы для близких и далёких объектов. В обоих вариантах сигнал\nпроверки равен Hₜxₜ. Для вычисления величины стереопоправки используем\nотдельную оптическую оценку β и текущую чувствительность.',11.2)
    text(.282,r'$s_{\rm stereo}\approx\dfrac{1}{1+h_t\,\beta_{\rm stereo}}-1,\qquad Z_i=\dfrac{fB}{d_i+\beta_{\rm stereo}}$',16)
    text(.199,'Слева приближение для всего шага. Справа точный пересчёт глубины точки,\nесли известна её поправка. В отдельном опыте брали медиану изменений\nглубины точек. На UCity APE снизилась до 1,142 м, на Sand выросла до 3,405 м.',11.2)
    text(.098,'В основных опытах q = 0,005 на √с, σβ = 0,30 пикселя, h₀ = 0,15 на пиксель. Шум наблюдения\nоценивали по согласованности движения в окнах 3 и 6 с. Параметры эмпирические.',9.6,gray)
    finish()
    page(3,'Что происходит при смене знака')
    text(.852,'В середине Sand переключили искусственную ошибку с −10% на +10%\nот исходной длины шага. Меняли вход проверки по движению. Смотрели,\nкогда она выдаст три отрицательные оценки подряд.',11.7)
    ax=fig.add_axes([.139,.518,.767,.217]);z=np.load('cache/switch-sand.npz')
    ax.axhline(0,color=gray,lw=.8);ax.axvline(0,color=navy,ls='--',lw=1)
    for label,key,col in [('Текущий метод','base',gray),('Вариант 2','kf_beta',green),('Вариант 2, быстрый','kf_beta_fast',orange)]:
        ax.plot(z['time'],100*z['step_-1_'+key],label=label,color=col,lw=2.2)
    ax.set_xlim(-18,77);ax.set_xlabel('Секунды от смены ошибки');ax.set_ylabel('Сигнал проверки, %');style(ax)
    ax.legend(loc='lower left',bbox_to_anchor=(-.035,1),frameon=False,ncol=3,fontsize=10)
    text(.439,'При обычных настройках ни один из двух фильтров не переключился за 76,8 с.\nС увеличением q растёт вес свежих измерений. Для варианта 2 при q = 0,01\nсмена знака заняла 65 с, при q = 0,02 уже 40,8 с.',11.4)
    text(.341,'Цена быстрой реакции на исходных записях',13,orange,True)
    text(.295,'При q = 0,02 APE на Ponds выросла с 3,68 до 4,50 м, на Tree Tunnel с 1,29\nдо 1,38 м. Постоянно повышать скорость обновления невыгодно.',11.4)
    text(.209,'Рекомендация',13,green,True)
    text(.167,'Оставить текущую версию основной. Вариант 2 стоит проверить на новых\nпоездках, особенно при переходе от близких объектов к далёким. Отдельно\nпроверить ускорение обновления при устойчивом расхождении датчиков.',11.3)
    finish()
