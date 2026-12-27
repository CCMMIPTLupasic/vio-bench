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
d=matrix('comparison')
def legend(ax,ncol=2):
    ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.005),frameon=False,ncol=ncol,fontsize=9.7)
series=[('gauss',-.155,'#8299AA','Вес по разбросу'),('continuous',.155,green,'С ограничением поправки')]
with PdfPages('TWIG-robust-turn.pdf',metadata={'Title':'TWIG-VIO. Устойчивость оценки курса к общей ошибке графа и треков'}) as doc:
    page(1,'Общая ошибка графа и треков на Sand','Проверка устойчивости')
    t(.847,'При общем искажении угла на −1% ошибка положения снизилась\nс 5,10 до 3,83 м. На чистых данных потеряли около 9 см.',11.7,green,True)
    h(.766,'APE на Sand при изменении координат треков, м')
    ax=fig.add_axes([.255,.445,.618,.248])
    yy=np.arange(3)
    for m,shift,c,label in series:
        r=read('pixels')+read('ray')
        a=[float(next(z['ape'] for z in r if z['route']=='sand' and z['model']==m and float(z['gain'])==g)) for g in [-.01,0,.01]]
        ax.barh(yy+shift,a,color=c,height=.266,label=label)
        for i,num in enumerate(a):ax.text(num+.08,i+shift,fmt(num),color=navy,va='center',fontsize=10.6)
    ax.set_yticks(yy,['Угол −1%','Без искажения','Угол +1%']);ax.invert_yaxis();ax.set_xlim(0,5.9);style(ax);legend(ax)
    t(.398,'В наблюдениях графа изменили приращения поворота. Целевые лучи KLT повернули на ту же\nдолю угла. В 95% случаев смещение пикселей не превышало 0,35 пикселя. Затем пересчитали\nстереопоправку, веса треков, курс, вертикаль, масштаб и траекторию.',10.3,gray)
    h(.274,'Почему согласие может подвести')
    t(.233,'Граф и трекер могут давать близкие оценки с одним и тем же смещением. Тогда разброс\nмал, а уверенность в ложном повороте высока. Мы ограничили вклад сильных отклонений\nот ожидаемой поправки, даже если граф и трекер согласны.',10.8)
    t(.128,'Это искусственное искажение на одном разбиении треков. Входные позы до проверки курса\nи граф для публикации остались прежними. Частоту таких сбоев в реальных данных не измеряли.',9.9,gray)
    finish()
    page(2,'На семи записях точность почти та же','Без искусственных искажений')
    t(.847,'На FoMo летом APE снизилась на 4,51%, на Sand выросла на 5,66%.\nСреднее относительное изменение по семи записям составило −0,13%.',11.7,green,True)
    h(.768,'Среднеквадратичная ошибка положения (APE), м')
    ax=fig.add_axes([.227,.401,.465,.295])
    for m,shift,c,label in series:ax.barh(y+shift,col(d,m,'ape'),color=c,height=.254,label=label)
    for i,(a,b) in enumerate(zip(col(d,'gauss','ape'),col(d,'continuous','ape'))):
        ax.text(3.12,i,fmt(a,4)+' → '+fmt(b,4),va='center',color=navy,fontsize=10.5)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,2.95);style(ax);legend(ax)
    t(.353,'Средние по восьми разбиениям треков. Одна настройка для всех поездок. Траектории совмещали\nс эталоном без изменения масштаба. Восемь разбиений используют одни и те же поездки.',10,gray)
    h(.263,'Как влияет дополнительная проверка курса по трекам')
    t(.221,'С одной пропорциональной поправкой к курсу на Sand получаем 2,44 м, на Ponds —\n2,83 м. Проверка курса по трекам снижает их до 1,63 и 2,73 м. На обеих записях FoMo\nи Rosario её вклад в изменение APE меньше 0,2 мм.',10.7)
    t(.124,'При старте с 25%, 50% и 75% записи новый вариант выиграл в 12 из 21 сравнения.\nМаксимальный проигрыш составил 1,03%. Начальные позы графа взяты из архива.',10.5,green,True)
    finish()
    page(3,'Откуда взялась поправка +0,097%','Оценка по отдельным записям')
    t(.847,'Взяли шесть других автомобильных фрагментов M3ED. Для каждого\nоценили, как ошибка гироскопа зависит от скорости поворота.',11.7,green,True)
    t(.764,r'$\overline{\omega}_{gyro}-\overline{\omega}_{ref}=b+\beta\,\overline{\omega}_{ref}+\varepsilon$',15,blue)
    t(.704,'В каждом окне 1,2 с усредняли угловую скорость вокруг вертикали. У регрессии есть\nсвободный член b для смещения нуля и наклон β для ошибки, пропорциональной скорости.',10.5)
    h(.617,'Оценка наклона β, %')
    ax=fig.add_axes([.32,.34,.542,.23])
    cal=read('calibration')
    for i,n in enumerate(['long','penno','hall_day','hall_night','penno_night','ritten']):
        a=float(next(r['pct'] for r in cal if r['route']==n and r['steps']=='10'))
        ax.barh(i,a,height=.56,color=blue)
        ax.text(a-.003,i,fmt(a,3),ha='right',va='center',fontsize=10.2,color=navy)
    ax.set_yticks(range(6),['Ponds Long','Penno, день','City Hall, день','City Hall, ночь','Penno, ночь','Rittenhouse'])
    ax.invert_yaxis();ax.set_xlim(-.18,0);ax.set_xticks([-.15,-.10,-.05,0]);style(ax)
    t(.287,'Для всех семи основных записей использовано одно значение k = 1 / (1 + медиана β) − 1.\nПри смещении времени IMU на ±5 мс и разных началах окон оценка менялась. В проверке\nс окнами 1,2 с медианный наклон лежал примерно от −0,096 до −0,071%.',10.7)
    h(.179,'Граница применимости')
    t(.138,'На пятисекундных поворотах изолированная поправка улучшила оценку гироскопа на\nчетырёх из шести калибровочных записей при исключении каждой из расчёта k.\nНа новом роботе коэффициент требует отдельной проверки.',10.6)
    finish()
    page(4,'Как ограничиваем поправку курса','Модель и ограничения')
    t(.847,'Каждый шаг получает малую поправку, пропорциональную скорости\nповорота. Дополнительный вклад графа и KLT ограничен по величине.',11.6,green,True)
    t(.763,r'$d=m-k\,\bar\omega,\qquad S=(0{,}005\,|\bar\omega|)^2$',14.5,blue)
    t(.7,r'$\Delta\psi=\Delta t\left(k\,\bar\omega+G\,\frac{S}{S+V}\,\frac{d}{1+d^2/S}\right)$',15,blue)
    t(.619,'Здесь ω — сглаженная скорость поворота текущей позы. Граф и KLT предлагают изменения\nугловой скорости. Если знаки совпадают, берём меньшее по модулю. Иначе вклад нулевой.\nСглаженное значение обозначено m, оценка дисперсии среднего — V.',10.4)
    t(.523,'Множитель G уменьшает влияние на прямых и при малом боковом ускорении. Последняя\nдробь ослабляет большие отклонения от kω. При S = 0 визуальную добавку пропускаем.\nКоэффициент 0,005, ограничения движения и форма последней дроби выбраны эмпирически.',10.4)
    h(.412,'Ошибка курса на исходной Sand, градусы')
    ax=fig.add_axes([.124,.179,.762,.159])
    u=np.load('result/sand-plot.npz')
    ax.axvspan(66.96,87,color='#E1F1EC')
    for m,shift,c,label in series:ax.plot(u['time'],u[m],color=c,lw=1.35,label=label)
    ax.set_xlim(0,155);ax.axhline(0,color=gray,lw=.6);ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#dce6ec');ax.set_axisbelow(True);legend(ax)
    t(.129,'По горизонтали — секунды. За выделенный разворот ошибка уменьшилась с +0,36° до +0,08°.\nНа всей поездке среднеквадратичная ошибка курса выросла с 0,23° до 0,43°. Оба расчёта\nвыполнены на одном разбиении относительно ориентации в начале поездки.',9.9,gray)
    finish()
