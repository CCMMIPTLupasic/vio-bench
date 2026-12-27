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
from scipy.stats import norm,laplace,t as student
import json
c=json.load(open('parameters.json'))
def grid(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ec')
def bars(ax,v,labels,low,high,k=2):
    colors=[green if x<0 else rust for x in v]
    ax.barh(range(len(v)),v,.57,color=colors)
    ax.set_yticks(range(len(v)),labels);ax.set_xlim(low,high);ax.invert_yaxis()
    ax.axvline(0,color=gray,lw=.8);style(ax)
    for i,x in enumerate(v):
        ax.text(x+np.sign(x)*(high-low)*.017,i,fmt(x,k),ha='right'if x<0 else 'left',va='center',color=navy,fontsize=9.4)
def lines(ax):
    ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),frameon=False,ncol=4,fontsize=9.1)
with PdfPages('TWIG-probability.pdf',metadata={'Title':'TWIG-VIO. Ошибки измерений и наблюдаемость смещения'}) as doc:
    page(1,'Какая модель описывает ошибки поворота','Вероятностная модель  /  измерения')
    t(.847,'Параметры оценили на шести отрезках M3ED. На четырёх других\nпроверили 3 850 визуальных и 4 950 инерциальных измерений. Для\nкаждого источника сравнили прогноз ошибки с эталонной ориентацией.',11.4,green,True)
    h(.736,'Ошибка угловой скорости по трекам KLT, °/с')
    rows=read('residuals');data=np.array([float(r['visual'])for r in rows])
    ax=fig.add_axes([.134,.443,.763,.209])
    bins=np.linspace(-.75,.75,61)
    ax.hist(data,bins=bins,weights=np.ones(len(data))/len(data)/np.diff(bins)[0],color='#c7d7e6',label='Измерения')
    xs=np.linspace(-.75,.75,501)
    for name,m,col0,lab in [('gauss',norm,gray,'Гаусс'),('laplace',laplace,rust,'Лаплас'),('student',student,blue,'Стьюдент')]:
        ax.plot(xs,m.pdf(xs,*c['visual'][name]),label=lab,color=col0,lw=2.)
    ax.set_ylabel('Плотность',color=gray);grid(ax);lines(ax)
    t(.393,'Среди трёх распределений с фиксированными параметрами для ошибки KLT лучше\nвсего подошло распределение Стьюдента, для гироскопа — Лапласа. Критерий —\nсредний отрицательный логарифм плотности на проверочных данных.',10.55)
    h(.282,'Насколько можно доверять интервалу в 68%')
    t(.24,'В интервал исходной оценки KLT попало 82,2% ошибок. Модель с учётом геометрии,\nрасхождения прямого и обратного треков и движения дала 77,5%. Обе оценки\nзавышают ширину интервала. Для гироскопа модель дала 71,1%.',10.6)
    t(.128,'Визуальная модель учитывает связь ошибок с гироскопом. На четырёх проверочных\nзаписях корреляция составила 0,43–0,70. У измерений общий эталон, а KLT использует\nгироскоп. Эти данные не позволяют установить физическую причину корреляции.',9.95,gray)
    finish()
    page(2,'Два смещения дают одно наблюдение','Совместная оценка  /  ограничение')
    t(.847,'По расхождению между KLT и гироскопом можно оценить общую\nпоправку. Чтобы разделить два постоянных смещения, нужна ещё\nодна независимая связь.',11.6,green,True)
    h(.74,'Модель одного шага вокруг вертикали')
    t(.683,r'$\omega_t=g_t+b+k\,g_t^{raw}+\epsilon_t$',16,blue)
    t(.623,r'$v_t=\omega_t+c-\lambda\epsilon_t+\eta_t$',16,blue)
    t(.559,'Здесь g — показание гироскопа после штатной коррекции нуля, v — оценка KLT,\nω — искомая угловая скорость. Остаточная поправка гироскопа b и сдвиг KLT c\nпостоянны на записи. Коэффициент k меняет масштаб измерения. Член λ описывает\nобщую часть ошибки. В η входят временная зависимость и редкие большие ошибки.',10.65)
    t(.419,r'$v_t-g_t=(b+c)+k\,g_t^{raw}+(1-\lambda)\epsilon_t+\eta_t$',15,blue)
    t(.35,'Если прибавить к b произвольное число и вычесть его из c, прогноз разности\nне изменится. Вращение с разной скоростью помогает оценить k при допущении,\nчто у KLT нет собственного пропорционального смещения.',10.7)
    h(.235,'Проверка на FoMo зимой')
    t(.19,'Поменяли местами априорные дисперсии b и c. Правдоподобие наблюдений\nсовпало до вычислительной погрешности. Интеграл оценённой угловой скорости\nизменился на 24,84°. Эта величина показывает чувствительность к допущениям.',10.6)
    t(.089,'Эталонного курса FoMo в этих записях нет. Проверяли разницу двух оценок.',9.8,gray)
    finish()
    page(3,'Ошибки соседних кадров связаны','Проверка  /  временная модель')
    t(.847,'Ввели затухающую во времени составляющую визуальной ошибки.\nПо шести калибровочным отрезкам получили время затухания 0,49 с.\nПрогноз расхождения KLT и гироскопа улучшился на всех семи записях.',11.35,green,True)
    h(.727,'Корреляция соседних ошибок прогноза')
    a=matrix('memory_scores')
    ax=fig.add_axes([.249,.397,.657,.255])
    for tag,c0,lab,d in [('white',gray,'Без памяти',-.17),('ar',green,'С памятью',.17)]:
        vals=col(a,tag,'corr');ax.barh(y+d,vals,height=.31,color=c0,label=lab)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.axvline(0,color=gray,lw=.7)
    ax.set_xlim(-.3,.8);style(ax);lines(ax)
    t(.35,'На Sand корреляция упала с 0,51 до 0,07. На Rosario сменила знак и выросла\nпо модулю. Вероятность наблюдаемых расхождений оценивали до обновления\nфильтра на текущем шаге.',10.55,gray)
    h(.235,'Что изменилось за 20 секунд')
    t(.188,'На четырёх записях M3ED ошибка суммы приращений курса за 20 с снизилась\nс 0,434° до 0,402°. Для гироскопа со штатной коррекцией нуля и фиксированным k\nона составила 0,415°. На одном шаге гироскоп оказался точнее совместной оценки\n(0,145 против 0,157°/с).',10.55)
    finish()
    page(4,'Как изменилось положение робота','Траектория  /  решение')
    t(.847,'Полная замена оценки курса ухудшила APE на четырёх записях из семи.\nНа FoMo зимой ошибка выросла с 0,594 до 1,609 м. Проверили более\nузкое изменение — передавать штатному алгоритму только оценку k.',11.3,green,True)
    h(.721,'Изменение APE с обновляемым k и памятью, %')
    ax=fig.add_axes([.251,.408,.66,.277])
    m=matrix('paths_prob');bars(ax,col(m,'hybrid','delta'),names,-6.15,1.8,3)
    t(.366,'Среднее снижение APE составило 1,29%, медианное — 0,15%. На Sand получили\n1,626 → 1,546 м, на FoMo летом — 0,2055 → 0,1975 м. Без памяти средний выигрыш\nбольше (1,64%), но при повторных стартах средняя ошибка выросла на 0,10%.',10.5)
    h(.25,'Почему сохраняем текущую конфигурацию')
    t(.204,'На 21 повторном старте выигрыш варианта с памятью составил всего 0,03%.\nПри общей искусственной ошибке −1% в дополнительных угловых измерениях\nграфа и KLT на Sand APE выросла с 3,84 до 4,27 м.',10.55)
    t(.109,'CPU, сохранённый граф и треки. APE — RMSE положения после совмещения SE(3). Восемь\nразбиений на запись, для повторных стартов одно. Точки старта — 25%, 50% и 75% записи.',9.65,gray)
    finish()
