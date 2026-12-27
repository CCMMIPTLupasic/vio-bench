import numpy as np, csv
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#50677b','ytick.color':'#29445b','xtick.labelsize':10,'ytick.labelsize':10})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
names=['Tree Tunnel','Ponds Short','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
y=np.arange(7)
def t(y,s,size=11.4,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title,tag):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    t(.954,'TWIG-VIO    /    '+tag.upper(),10,green,True)
    t(.954,'22.12.2026',10,gray,x=.832)
    t(.909,title,20.5,navy,True)
    t(.043,'CPU    /    TWIG-VIO    /    KLT    /    ¹ UCity — фрагмент от 216 с',9,gray)
    t(.043,f'{i}    /    2',9,gray,x=.858)
def finish():
    fig.canvas.draw()
    for a in fig.texts:
        bb=a.get_window_extent().transformed(fig.transFigure.inverted())
        assert bb.x1<.955 and bb.y0>.015,(a.get_text(),bb)
    doc.savefig(fig);plt.close(fig)
def h(y,s): t(y,s,13,green,True)
def fmt(v,k=2):return f'{float(v):.{k}f}'.replace('.',',')
a=read('summary.csv')
def vals(k):return np.array([float(r[k])for r in a])
def dotplot(ax,keys,ylab,dx,lim,ticks):
    ax.axvline(0,color='#899AA8',lw=1)
    for i in np.arange(len(ylab)):ax.axhline(i,color='#EDF1F3',zorder=-1)
    for v,color,label,offset in keys:
        ax.scatter(v,np.arange(len(v))+offset,s=33,c=color,label=label,zorder=3)
    ax.set_yticks(range(len(ylab)),ylab);ax.set_xlim(*lim);ax.set_xticks(ticks)
    ax.set_ylim(len(ylab)-.55,-.58);ax.tick_params(length=0,pad=6)
    ax.legend(loc='lower left',bbox_to_anchor=(-.04,1.005),frameon=False,ncol=3,fontsize=10,columnspacing=1.1,handletextpad=.1)
    ax.set_xlabel(dx,fontsize=10,color=gray,labelpad=5)
with PdfPages('TWIG-KLT.pdf')as doc:
    page(1,'Коррекция курса по текущим трекам KLT','проверка переноса')
    t(.857,'На Ponds Short и Sand ошибка снизилась. На Tree Tunnel и UCity она выросла.\nПри смене точки старта среднее изменение APE составило +0,25%.',12)
    h(.785,'Изменение APE относительно исходного TWIG, %')
    t(.753,'Левее нуля — меньше ошибка. На каждой записи усреднены восемь разбиений данных.',10.4,gray)
    ax=fig.add_axes([.238,.44,.67,.242])
    dotplot(ax,[(100*(vals('sift')/vals('base')-1),blue,'SIFT через 8 шагов',-.18),(100*(vals('control')/vals('base')-1),gray,'Контроль',0),(vals('change'),green,'KLT на каждом шаге',.18)],names,'Изменение APE, %',(-11,12),[-10,-5,0,5,10])
    h(.353,'Вклад визуальной поправки зависит от маршрута')
    t(.32,'На Sand исходная APE равна 1,63 м. Фильтр без угловой поправки KLT даёт 1,79 м,\nс ней — 1,54 м. На Ponds Short фильтр даёт 2,52 м, а добавка от KLT — ещё 3 см.\nВ контроле сохранены те же веса и информация о доступности KLT.',11.3)
    t(.237,'На FoMo и Rosario фильтр почти всегда подавлял обновления. Проверка на этих\nзаписях мало говорит о переносимости самой поправки.',11.3)
    h(.172,'Стоимость обновления')
    t(.14,'В среднем 0,124 мс на шаг CPU по 8 258 шагам. Использованы готовые повороты KLT\nи интегралы ускорения. Время трекинга, построения графа и расчёта скорости сюда\nне входит. Потоковая и пакетная версии совпали с точностью лучше 10⁻⁶ м.',10.9)
    finish()
    page(2,'Какая информация нужна для оценки курса','анализ ошибки')
    t(.854,'На коротком интервале можно точнее оценивать поворот и всё же сильнее\nотклоняться от маршрута. На Tree Tunnel это видно при смене длины окна.',12)
    h(.782,'Как изменилась ошибка поворота на M3ED')
    data=read('yaw.csv')
    def rel(span):
        def get(model):return np.array([float(r['rmse'])for r in data if r['model']==model and int(r['steps'])==span])
        return 100*(get('klt')/get('base')-1)
    ax=fig.add_axes([.24,.535,.66,.16])
    dotplot(ax,[(rel(80),blue,'Окно 9,6 с',-.1),(rel(480),green,'Окно 57,6 с',.1)],names[:4],'Изменение среднеквадратичной ошибки курса, %',(-30,20),[-30,-20,-10,0,10,20])
    t(.466,'Сравнение с эталонным относительным поворотом вокруг вертикали. Окна перекрываются.',9.8,gray)
    h(.412,'Почему важны пропуски на Sand')
    t(.379,'KLT дал поворот на 905 из 1 278 шагов. Суммарная разница между поворотами\nгироскопа и TWIG на этих шагах равна −3,29°, на остальных +1,76°. Если пропускать\nобновления вместе с треками, часть компенсирующих отклонений теряется.',11.2)
    t(.296,'При пропуске используем гироскоп с последней оценкой доверия к визуальному\nканалу. Фильтр учитывает накопленную ошибку всей поправки. Эта схема остаётся\nэкспериментальной и требует проверки при длительном выпадении треков.',11.2)
    h(.195,'Граница наблюдаемости')
    t(.161,'Разность показаний двух источников даёт только разность их смещений. Оценить\nкаждое по отдельности поможет независимое измерение или калиброванная модель.\nНа Scout можно проверить связь бокового ускорения со скоростью и поворотом.\nДля этого придётся учесть наклон, положение IMU и боковое скольжение.',10.9)
    finish()
