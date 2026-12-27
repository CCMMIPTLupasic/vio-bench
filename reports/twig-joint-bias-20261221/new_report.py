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
d=matrix("scores")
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
from sources import sources
def grids(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ec')
def article(y,i):
    title,url,s=sources[i]
    fig.text(.067,y,title,ha='left',va='top',color=blue,fontweight='bold',fontsize=11.2,url=url)
    t(y-.029,s,10.15)
with PdfPages('TWIG-error-models.pdf',metadata={'Title':'TWIG-VIO. Модели ошибки угла и их влияние на траекторию'}) as doc:
    page(1,'Почему точный угол не гарантирует точный путь','Sand  /  диагностика')
    t(.847,'Когда модуль курса получает эталонные повороты вместо двух визуальных\nоценок, он исправляет только часть накопленной ошибки. На Sand это\nухудшило траекторию. Подстановка эталона напрямую дала другой результат.',11.2,green,True)
    h(.74,'Ошибка положения на Sand, м  •  один и тот же набор треков')
    ax=fig.add_axes([.391,.548,.498,.177])
    r=read('sand_probe')
    v=[float(r[j]['ape']) for j in [4,0,1,3,5]]
    ax.barh(np.arange(5),v,color=[gray,green,rust,rust,blue],height=.62)
    for i,val in enumerate(v):ax.text(val+.055,i,fmt(val),va='center',color=navy,fontsize=10)
    ax.set_yticks(np.arange(5),['Без модуля курса','Текущая конфигурация','Эталон вместо KLT','Эталон вместо KLT и графа','Прямая коррекция по эталону'])
    ax.invert_yaxis();style(ax);ax.set_xlim(0,3.98)
    h(.483,'Ошибка курса относительно начального направления, °')
    ax=fig.add_axes([.139,.238,.759,.186])
    a=np.load('sand_trace.npz');ok=a['valid']
    ax.axvspan(67,87,color='#EDF2F6')
    for key,label,c in [('continuous','Текущая',green),('gt_both','Эталон через модуль',rust),('direct_gt','Прямая коррекция',blue)]:
        ax.plot(a['t'][ok],a[key][ok],label=label,color=c,lw=1.35)
    ax.set_xlim(0,155);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),ncol=3,fontsize=9.2,frameon=False)
    ax.set_xlabel('Время, с',color=gray);grids(ax)
    t(.164,'На повороте 67–87 с текущая схема ошиблась на +0,08°, с двумя эталонными\nвходами — на −0,43°. Отсутствующие треки остались пропусками. Прямая коррекция\nиспользует эталон на каждом доступном шаге. Это диагностика, недоступная на роботе.',10.25)
    t(.084,'Средняя APE по восьми разбиениям для текущей схемы и двух эталонных входов — 1,63 и 2,37 м.',9.45,gray)
    finish()
    page(2,'Ошибка KLT зависит от геометрии кадра','Визуальная модель')
    t(.845,'Взяли 3 850 пар кадров с оценкой поворота KLT и эталоном. Перенесли\nнеопределённость координат и диспаратности через локальную задачу\nоценки движения в неопределённость угловой скорости σ.',11.3)
    h(.736,'Ошибка угловой скорости KLT в двух четвертях выборки, °/с')
    rows=[r for r in read('vision_stats') if r['signal']=='std' and r['model']=='klt']
    ax=fig.add_axes([.244,.449,.651,.225])
    addbar(ax,[(np.array([float(r[k])for r in rows]),l,c) for k,l,c in [('low','Малая σ',green),('high','Большая σ',rust)]],names[:4],3)
    t(.399,'Границы четвертей определены отдельно на каждом маршруте. На Sand ошибка\nв верхней четверти выше в 1,33 раза, на UCity — в 4,07 раза. Показана RMSE.',10.35,gray)
    h(.323,'Какое распределение лучше описывает ошибку')
    t(.282,r'$e_i=\sigma_i(\mu+s\,T_{\nu}),\quad T_{\nu}\sim t_{\nu}$',15.8,blue)
    t(.225,'Для каждой записи обучали параметры на трёх остальных. Распределение\nСтьюдента с индивидуальной σ превзошло его вариант с постоянным разбросом\nпо средней логарифмической плотности на всех четырёх записях.',10.75)
    t(.128,'Среди моделей с индивидуальной σ на трёх записях выиграл Стьюдент, на UCity —\nЛаплас. Интервал модели Стьюдента с заявленным покрытием 90% содержал от 84%\nдо 95% наблюдений. Перенос на другую камеру пока не проверен.',10.05,gray)
    finish()
    page(3,'Когда можно оценить чувствительность IMU','Инерциальная модель')
    t(.848,'Для оценки чувствительности важно изменение скорости поворота.\nПри постоянной скорости ошибка масштаба гироскопа и сдвиг нуля\nдают одну и ту же форму ошибки.',11.5,green,True)
    t(.751,r'$z_i=\omega_{graph,i}-\omega_{gyro,i}\simeq a_j+\kappa\,\omega_i+\epsilon_i$',15.3,blue)
    t(.69,r'$I_\kappa=\sum_j\sum_{i\in j} w_i(\omega_i-\bar{\omega}_j)^2$',15.3,blue)
    t(.612,'Разбиваем данные на отрезки j. У каждого свой свободный сдвиг a. Вычитаем\nсредневзвешенную скорость отрезка. Оставшийся разброс даёт информацию\nо коэффициенте κ при условии, что визуальная оценка не искажает масштаб.',10.6)
    h(.511,'Средняя ошибка графа на соседних шагах тройки кадров, °/с')
    ax=fig.add_axes([.248,.244,.627,.207])
    p=[r for r in read('phase')if r['source']=='graph']
    for k,m,c,shift in [('first','Первый шаг',rust,-.17),('second','Второй шаг',blue,.17)]:
        v=np.array([float(r[k])for r in p])
        ax.barh(np.arange(4)+shift,v,.31,color=c,label=m)
        for i,u in enumerate(v):ax.text(u+np.sign(u)*.003,i+shift,fmt(u,3),ha='right' if u<0 else 'left',va='center',color=c,fontsize=9)
    ax.axvline(0,color=gray,lw=.8);ax.set_yticks(range(4),names[:4]);ax.invert_yaxis();ax.set_xlim(-.13,.14)
    style(ax);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),frameon=False,ncol=2,fontsize=9.8)
    t(.192,'На Sand среднее двух шагов снизило RMSE угловой скорости с 0,239 до 0,129°/с.\nЗдесь изменился интервал измерения. Влияние на путь проверили отдельно.',10.65)
    t(.124,'В модели со свободным сдвигом на каждом отрезке в 5 с оценка κ на Sand составила\n+0,037% при расчётной σ 0,130%. В окнах 2 и 10 с получили −0,088% и +0,122%.\nЭту оценку нельзя выдавать за измеренную калибровку датчика.',10,gray)
    finish()
    page(4,'Что дало изменение модели ошибки','Семь записей')
    t(.847,'Ни один вариант не показал устойчивого преимущества по APE. На уровне пар\nкадров геометрия помогает предсказать разброс ошибки KLT.\nПри переносе этого сигнала в оценку курса выигрыш оказался мал.',11.2,green,True)
    h(.736,'Изменение APE относительно фиксированной калибровки, %')
    ax=fig.add_axes([.375,.464,.513,.239])
    rows={r['model']:r for r in read('deltas')}
    labs=['Пары, постоянные параметры','Пары, дрейф bias и κ','Чередование ошибки графа','Локальный сдвиг, общий κ','Временная ошибка видео¹','Вес по геометрии KLT','Без веса по разбросу']
    ids=['pair_static','pair','phase','schur','bias_rw','weight_replace','weight_none']
    v=np.array([float(rows[m]['mean'])for m in ids])
    ax.barh(y,v,.56,color=[rust if u>0 else green for u in v])
    for i,u in enumerate(v):ax.text(u+np.sign(u)*.04,i,fmt(u),color=navy,va='center',ha='left' if u>0 else 'right',fontsize=9.5)
    ax.set_yticks(y,labs);ax.set_xlim(-1.24,2.88);ax.invert_yaxis();style(ax);ax.axvline(0,color=gray,lw=.8)
    t(.411,'Левее нуля — меньше ошибка. На каждой записи усреднили восемь разбиений KLT, затем\nусреднили проценты по семи записям. ¹ Смещение IMU дрейфует, ошибка видео затухает.',9.95,gray)
    h(.335,'Почему сохраняем исходный вариант')
    t(.297,'На Sand геометрический вес снизил APE с 1,626 до 1,586 м. Без веса по\nразбросу получили 1,558 м. При общей ошибке угла −1% эти же варианты\nдали 3,84, 3,92 и 4,08 м соответственно.',11.05)
    t(.203,'Оба изменения выиграли на трёх записях из семи. На 21 повторном старте\nих средняя относительная ошибка выросла примерно на 0,02%. Это отрезки\nтех же маршрутов. Доказательств переноса на новые поездки пока нет.',10.9)
    t(.105,'В расчёте на CPU использованы сохранённые граф и треки. Сравнение включает повторную\nоценку курса, вертикали, масштаба, скоростей и выходных поз. APE посчитана после\nжёсткого совмещения без подгонки масштаба.',9.6,gray)
    finish()
    page(5,'Семь работ о моделировании ошибок','Литература')
    t(.854,'Синие заголовки открывают первоисточники. Проверенные в TWIG модели описаны\nна предыдущих страницах. Нейросети из этих работ мы не переобучали.',10.8,gray)
    for i in range(len(sources)):article(.79-.102*i,i)
    finish()
