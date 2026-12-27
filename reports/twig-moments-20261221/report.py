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
from prior import value
d=matrix('compare')
def lines(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ec')
def bars(ax,series,labels,nd=3):
    yy=np.arange(len(labels))
    step=.77/len(series)
    mx=max(max(vals) for vals,_,_ in series)
    for i,(vals,label,c) in enumerate(series):
        pos=yy+step*(i-(len(series)-1)/2)
        ax.barh(pos,vals,height=step*.91,label=label,color=c)
        for yi,v in zip(pos,vals):ax.text(v+mx*.015,yi,fmt(v,nd),va='center',color=c,fontsize=9.6)
    ax.set_yticks(yy,labels);ax.set_xlim(0,mx*1.22);ax.invert_yaxis()
    style(ax);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),frameon=False,ncol=len(series),fontsize=9.5)
with PdfPages('TWIG-bias-state.pdf',metadata={'Title':'TWIG-VIO. Сглаживание поправки курса и перенос калибровки'}) as doc:
    page(1,'Сглаживание помогает не на каждом маршруте','Оценка поворота')
    t(.847,'На Sand фильтр с памятью 5 с выиграл 9 см у того же фильтра без\nдополнительного сглаживания. На Ponds потерял 12 см.',11.6,green,True)
    h(.766,'Как меняется APE относительно фиксированной поправки, %')
    ax=fig.add_axes([.249,.408,.63,.291])
    for m,c,label,shift in [('gated',gray,'Без сглаживания',-.23),('smooth',blue,'1 с',0),('slow',green,'5 с',.23)]:
        v=100*(col(d,m,'ape')/col(d,'continuous','ape')-1)
        ax.barh(y+shift,v,.195,label=label,color=c)
    ax.axvline(0,color=navy,lw=.9);ax.set_yticks(y,names);ax.invert_yaxis();style(ax)
    ax.set_xlim(-8,15);ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.005),frameon=False,ncol=3,fontsize=10)
    t(.359,'Левее нуля — меньше ошибка. У всех трёх вариантов один фильтр состояния.\nВремя в легенде относится только к дополнительному сглаживанию его выхода.',10,gray)
    h(.288,'Что сравнивали')
    t(.252,'Смещение нуля и чувствительность оцениваем по ходу движения. Их вклад\nв курс усиливаем на поворотах. На FoMo летом без этого ограничения\nошибка выросла с 0,2055 до 1,300 м. С ограничением получили 0,234 м.')
    t(.151,'APE — среднеквадратичная ошибка положения после совмещения без подгонки\nмасштаба. Взяли среднее по восьми разбиениям треков KLT на каждой записи.\nПовторные разбиения не дают новых маршрутов для проверки переноса.',10,gray)
    finish()
    page(2,'Откуда взялась поправка +0,097%','Калибровка')
    t(.845,'На шести других записях M3ED сравнили гироскоп с эталонным поворотом\nза 1,2 с. Для каждой записи оценили наклон ошибки относительно скорости\nповорота, отдельно оставив свободное смещение нуля.',11.2)
    t(.755,r'$\omega_g = (1+s)\,\omega_* + b,\qquad k_0 = 1/(1+\mathrm{median}(s))-1$',15,blue)
    t(.707,'Здесь ω* — эталон, s — ошибка чувствительности. В TWIG коэффициент k₀\nпоправляет сглаженную скорость поворота позы. Это приближение.',10.7)
    h(.62,'Sand • APE при разной калибровке, м')
    ax=fig.add_axes([.158,.346,.716,.227])
    r=sorted([row for row in read('spread') if row['route']=='sand' and row['model']!='median'],key=lambda x:float(x['coefficient']))
    x=[100*float(z['coefficient']) for z in r];v=[float(z['ape']) for z in r]
    ax.plot(x,v,'o-',color=blue,label='Шесть отдельных оценок')
    ax.scatter([100*value()],[float(d['sand','continuous']['single'])],s=80,color=rust,zorder=4,label='Медианная калибровка')
    ax.set_xlabel('Поправка к скорости поворота, %',color=gray,labelpad=6)
    lines(ax);ax.legend(frameon=False,fontsize=9.5)
    t(.269,'Один и тот же набор треков. Взяли по очереди все шесть поправок без выбора\nпобедителя. На Sand получили 1,55–1,77 м, на Ponds — 2,68–2,79 м.',10.7)
    h(.189,'Что это говорит о переносе')
    t(.151,'На Sand нет резкого минимума у +0,097%. Результат плавно, но заметно\nзависит от величины поправки. Перенос одной калибровки между разными\nдатчиками предстоит проверить на новых записях.',10.9)
    finish()
    page(3,'Что переносим из шага t в шаг t + 1','Модель и проверка')
    t(.847,'Фильтр хранит две поправки и их совместную неопределённость. Первая\nкомпенсирует постоянный сдвиг, вторая растёт вместе со скоростью поворота.')
    t(.765,r'$z_t=\omega_{graph,t}-\omega_{g,t}\simeq a_t+\kappa_t\,\omega_{g,t}+\varepsilon_t,\qquad x_t=(a_t,\kappa_t)^T$',14,blue)
    t(.705,r'$\hat x^-_{t+1}=\hat x_t,\qquad P^-_{t+1}=P_t+Q\,\Delta t$',14,blue)
    t(.646,'Если граф точен, a ≈ −b и κ ≈ −s. Фильтр Калмана корректирует прогноз по\nрасхождению с графом. Q задаёт скорость изменения параметров. При Q = 0\nони постоянны, но их оценка уточняется с каждым доступным наблюдением.',10.7)
    h(.551,'Ошибка угла на следующих 1,2 с • RMSE, градусы')
    ax=fig.add_axes([.237,.235,.655,.253])
    f=matrix('forecast')
    bars(ax,[(np.array([float(f[n,m]['rmse'])for n in ROUTES[:4]]),l,c)for m,l,c in [('existing','Штатная поправка',gray),('static','Q = 0',green),('random_walk','С дрейфом',blue)]],names[:4])
    t(.181,'На входе каждого окна замораживаем параметры и применяем их к следующим\n10 приращениям гироскопа. Ошибку считаем по проекции на вертикаль относительно\nэталона. Всего 489 непересекающихся окон M3ED. При Q = 0 результат лучше, чем\nс дрейфом, на трёх записях. Штатная поправка точнее обоих вариантов на первых двух.',9.85,gray)
    finish()
    page(4,'Как ошибка видео попадает в оценку гироскопа','Проверка устойчивости')
    t(.847,'Если граф и треки одинаково занижают угол, их согласие может усилить\nошибку. Сглаживание сохраняет такое расхождение на следующих шагах.',11.3,green,True)
    h(.765,'Sand • APE при общем искажении поворота, м')
    ax=fig.add_axes([.227,.438,.677,.256])
    bars(ax,[(np.array([float(d['sand',m][k])for k in ('neg','single','pos')]),l,c)for m,l,c in [('continuous','Фиксированная',gray),('slow','Фильтр, 5 с',rust),('bounded','Предел на сумму¹',green)]],['−1%','Без искажения','+1%'],2)
    t(.383,'Изменены только приращения графа и KLT на входе модуля курса. Исходные позы\nи IMU сохранены. Для всех столбцов использовано одно разбиение треков.\n¹ В отдельном варианте сглаживаем 1 с и ограничиваем всю поправку функцией Коши.',9.9,gray)
    h(.286,'Почему одной памяти мало')
    t(.247,'При одинаковых показаниях возможны два объяснения. Гироскоп занижает\nугол при точном видео. Или гироскоп точен, а видео завышает угол. По одной\nразности сигналов выбрать объяснение нельзя.',11.0)
    t(.151,'Для переноса на Scout я бы измерил сдвиг в покое и чувствительность на поворотах\nс внешним ориентиром. Затем зафиксировал бы калибровку и проверил новые заезды\nбез подбора параметров по их APE.',10.3,green,True)
    finish()
