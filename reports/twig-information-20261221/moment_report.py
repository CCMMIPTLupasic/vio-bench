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
    t(.043,f'{i}    /    2',9,gray,x=.858)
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
d=matrix('moment_summary')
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
with PdfPages('TWIG-moments.pdf',metadata={'Title':'TWIG-VIO. Можно ли доверять устойчивому расхождению углов?'}) as doc:
    page(1,'Два момента почти не изменили ошибку пути','Оценка поворота')
    t(.847,'Среди четырёх вариантов лучший по средней относительной APE выиграл\nу EMA 5 с на 0,17%. При повторных стартах он уступил на 0,05%.',11.6,green,True)
    h(.769,'Изменение APE относительно EMA 5 с, %')
    ax=fig.add_axes([.237,.495,.634,.235])
    change=100*(col(d,'long','ape')/col(d,'slow','ape')-1)
    ax.barh(y,change,.58,color=[green if v<0 else rust for v in change])
    for i,v in enumerate(change):
        ax.text(v+(.055 if v>=0 else -.055),i,fmt(v,2),ha='left' if v>=0 else 'right',va='center',fontsize=10,color=navy)
    ax.axvline(0,color=gray,lw=.8);ax.set_xlim(-4.1,1.52);ax.set_yticks(y,names);ax.invert_yaxis();style(ax)
    t(.452,'Левее нуля — меньше ошибка. На Ponds APE снизилась с 2,853 до 2,758 м.\nОтносительно прежней фиксированной поправки средняя ошибка выросла на 1,38%.',10.2,gray)
    h(.379,'Sand • APE при общей ошибке угла графа и треков, м')
    ax=fig.add_axes([.212,.163,.676,.157])
    addbar(ax,[(np.array([float(d['sand',m][k])for k in ('neg','single','pos')]),l,c)for m,l,c in [('continuous','Фиксированная',gray),('slow','EMA 5 с',blue),('long','Два момента 5 с',green)]],['−1%','Без искажения','+1%'])
    t(.12,'Сверху — восемь разбиений треков KLT на запись, у записей равный вес. Снизу — одно\nразбиение, меняли только два угловых сигнала на входе модуля курса. Исходные позы\nсохранены. APE измерена после жёсткого совмещения без изменения масштаба.',9.75,gray)
    finish()
    page(2,'Когда стоит обновлять поправку гироскопа','Проверка гипотезы')
    t(.847,'Из расхождения графа и гироскопа вычитаем уже предсказанную ошибку.\nОстаток e подсказывает, как обновить смещение нуля. Для поправки\nчувствительности дополнительно учитываем скорость поворота ω.',11.05)
    t(.75,r'$g_t=(e_t,\;\omega_t e_t),\quad m_t=\mathrm{EMA}(g_t),\quad v_t=\mathrm{EMA}(g_t^2)$',15,blue)
    t(.697,r'$r_t=\mathrm{clip}(m_t^2/v_t,\,0,\,1),\quad x_t=x^-_t+(r_t\odot K_t)\,e_t$',15,blue)
    t(.631,'Коэффициент r меняет шаг фильтра Калмана K отдельно по двум компонентам.\nСравнили постоянные времени 1/1, 1/5 и 5/5 с. Ещё в одном варианте вес\nуменьшал уже вычисленную поправку только на выходе фильтра.',10.8)
    h(.525,'Как часто поправка уменьшала ошибку следующих 1,2 с')
    a=read('diagnostic')
    ax=fig.add_axes([.266,.323,.618,.14])
    for i,(g,l,c) in enumerate([('low','Нижняя четверть весов',gray),('high','Верхняя четверть весов',green)]):
        p=np.arange(2)+(i-.5)*.33
        v=[sum(int(r['improvement']) for r in a if r['component']==k and r['group']==g) for k in ('bias','scale')]
        ax.barh(p,np.array(v)/121*100,.30,color=c,label=l)
        for xi,pi in zip(v,p):ax.text(xi/121*100+1,pi,f'{xi} из 121',va='center',color=c,fontsize=10)
    ax.set_xlim(0,75);ax.set_yticks([0,1],['Смещение нуля','Чувствительность']);ax.invert_yaxis();style(ax)
    ax.set_xticks([0,20,40,60],['0%','20%','40%','60%']);ax.legend(loc='lower left',bbox_to_anchor=(-.12,1),ncol=2,frameon=False,fontsize=9.6)
    t(.277,'Дополнительная проверка веса на 489 окнах четырёх записей M3ED. Взяли\nобычный фильтр и моменты 1/1 с. Каждую поправку проверяли отдельно относительно\nштатной оценки. Четверти выделяли внутри каждой записи только для анализа.',10.1,gray)
    h(.188,'Высокий вес слабо предсказывает пользу')
    t(.151,'Даже для верхней четверти по чувствительности RMSE угла выросла с 0,0516°\nдо 0,0534°. Последовательная ошибка видео тоже даёт устойчивый знак. По нему\nодному нельзя установить, какой датчик ошибся.',10.5)
    finish()
