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
    t(.043,f'{i}    /    3',9,gray,x=.858)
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
d=matrix("bias_scores")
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
with PdfPages('TWIG-visual-bias.pdf',metadata={'Title':'TWIG-VIO. Систематическая ошибка оценки поворота по трекам'}) as doc:
    page(1,'Десять ошибок подряд в одну сторону','UCity¹  /  визуальная оценка')
    t(.847,'За 1,2 с эталонный поворот составил +2,16°. По трекам KLT получилось\nоколо +4,14°. Оценка графа на том же участке ошиблась лишь на +0,005°.',11.4,green,True)
    h(.766,'Накопленная ошибка поворота с начала участка, °')
    ax=fig.add_axes([.142,.498,.743,.197]);grids(ax)
    a=[r for r in read('series') if r['route']=='city' and 310.799<=float(r['start'])<311.999]
    assert len(a)==10
    x=np.arange(11)*.12
    for tag,c,lab in [('error',rust,'По трекам KLT'),('corrected',green,'С поправкой'),('graph',blue,'По графу')]:
        v=[float(r[tag]) if tag!='corrected' else float(r['error'])-float(r['est']) for r in a]
        ax.plot(x,np.r_[0,np.cumsum(v)*.12],color=c,label=lab,lw=2,marker='o',ms=4)
    ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.),frameon=False,ncol=3,fontsize=9.6)
    ax.set_xlim(0,1.2);ax.set_xlabel('Время от начала участка 310,8–312,0 с',color=gray)
    t(.422,'Суммируем проекции приращений на вертикаль. При последовательном умножении вращений\nошибка KLT составила +1,97°, после поправки +1,84°. На этом резком сбое фильтр\nуспел компенсировать только 0,13°.',10.4,gray)
    h(.322,'Какая часть ошибки точек исказила угол')
    t(.281,'Для каждой точки вычислили, куда она попала бы при эталонном движении\nи имеющейся глубине. Разложили отклонение трека на две составляющие\nвдоль и поперёк смещения, вызванного переносом камеры.',10.9)
    t(.185,'Если убрать продольную составляющую, ошибка угла на участке меняется\nс +1,97° до −0,02°. Если убрать поперечную, остаётся +1,81°.',10.95,green,True)
    t(.111,'Это диагностика с эталонной траекторией. Продольное отклонение может возникнуть\nиз-за неверной глубины или сдвига самого трека. Участок выбран как крайний случай.',9.85,gray)
    finish()
    page(2,'Как отделить сдвиг KLT от смещения IMU','Три параметра')
    t(.847,'У графа и KLT один гироскоп. Его смещение входит в обе разности.\nДополнительный сдвиг v влияет только на поворот, измеренный по трекам.',11.4,green,True)
    t(.765,r'$\omega_{graph}-\omega_g\;\simeq\; a_t+\kappa\,\omega_g+\epsilon_{graph}$',15.8,blue)
    t(.708,r'$\omega_{KLT}-\omega_g\;\simeq\; a_t+\kappa\,\omega_g+v_t+\epsilon_{KLT}$',15.8,blue)
    t(.643,'Здесь a — медленная поправка к нулю гироскопа, κ — постоянная относительная\nпоправка чувствительности. Для v сохраняем долю предыдущего значения\nexp(−Δt / τ). Чем дольше нет подтверждения, тем ближе прогноз к нулю.',10.7)
    h(.539,'Ошибка угловой скорости KLT на следующей паре шагов, °/с')
    f=matrix('bias_angles')
    ax=fig.add_axes([.23,.263,.66,.209])
    addbar(ax,[(np.array([float(f[n,m]['visual_rmse']) for n in ROUTES[:4]]),lab,c)for m,lab,c in [('no_visual','Исходная оценка',gray),('short','После прогноза, τ = 1 с',green)]],names[:4],3)
    t(.215,'По 3 850 валидным приращениям RMSE снизилась с 0,267 до 0,246°/с. Оценку v\nвычисляли по предыдущим парам шагов. Входы фильтра не содержат эталона.',10.5)
    t(.144,'В обновлении учтены общий шум гироскопа, геометрия треков и вес по распределению\nСтьюдента. В контроле с гауссовским обновлением вышло 0,240°/с. Если граф и KLT\nошибаются одинаково, единственной разности между ними недостаточно.',10,gray)
    finish()
    page(3,'Основной выигрыш пришёлся на Sand','Точность траектории')
    t(.847,'С добавлением v к совместному фильтру APE на Sand снизилась с 2,13\nдо 1,54 м. На остальных шести записях относительная ошибка в среднем\nвыросла на 0,27%.',11.4,green,True)
    h(.741,'Изменение APE относительно прежней калибровки, %')
    ax=fig.add_axes([.225,.392,.673,.282])
    for m,c,label,shift in [('no_visual',gray,'Два параметра',-.17),('short',green,'Три параметра, τ = 1 с',.17)]:
        v=100*(col(d,m,'ape')/col(d,'continuous','ape')-1)
        ax.barh(y+shift,v,.31,label=label,color=c)
        for i,u in enumerate(v):ax.text(u+np.sign(u)*.32,i+shift,fmt(u,1) if abs(u)>=.1 else '≈0',ha='left' if u>=0 else 'right',va='center',color=c,fontsize=9)
    ax.axvline(0,color=navy,lw=.8);ax.set_yticks(y,names);ax.invert_yaxis();style(ax)
    ax.set_xlim(-9,37);ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.005),frameon=False,ncol=2,fontsize=10)
    t(.343,'Левее нуля — меньше ошибка. На каждой записи усреднили восемь разбиений KLT.\nСреди семи записей у каждой одинаковый вес. APE измерена после жёсткого\nсовмещения без изменения масштаба.',10.05,gray)
    h(.246,'Что мешает заменить прежнюю калибровку')
    t(.204,'В среднем три параметра дали на 1,59% больше ошибки, чем прежняя схема.\nПри общем искусственном искажении углов графа и KLT на −1% ошибка на Sand\nвыросла до 7,99 м. В тех же условиях у прежней схемы 3,84 м.',10.65)
    t(.109,'Сохранены треки, исходный граф и IMU. На CPU пересчитаны поправки, масштаб,\nскорости и траектории. Для стресс-теста использовано одно разбиение треков.',10,gray)
    finish()
