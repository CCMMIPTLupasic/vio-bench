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
    t(.043,f'{i}    /    4',9,gray,x=.858)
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
d=matrix('comparison')
x=col(d,'unshrunk');v=col(d,'pixel')
def smooth(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='y',color='#dce6ec')
with PdfPages('TWIG-common.pdf',metadata={'Title':'TWIG-VIO. Разброс треков и систематическая ошибка масштаба'}) as doc:
    page(1,'Общая поправка к длине шага','Результат')
    t(.847,'Средний APE снизился на 6,32%. Самый большой выигрыш на Ponds,\nгде ошибка положения сократилась с 3,85 до 3,07 м.',12.2,green,True)
    h(.766,'Изменение APE относительно TWIG strict, %')
    t(.724,'Левее нуля — улучшение. Справа указаны средние ошибки положения в метрах.',10.6,gray)
    ax=fig.add_axes([.232,.373,.485,.294])
    for i,(p,a,b) in enumerate(zip(x,col(d,'unshrunk','base'),col(d,'unshrunk','ape'))):
        c=green if p<0 else rust
        ax.barh(i,p,color=c,height=.56)
        ax.text(p+(.45 if p>0 else -.45),i,('+' if p>0 else '−')+fmt(abs(p)),ha='left' if p>0 else 'right',va='center',color=c,fontsize=10,fontweight='bold')
        ax.text(5.5,i,fmt(a,4)+' → '+fmt(b,4),va='center',fontsize=10.4,color=navy)
    style(ax,(-26,4.35));ax.set_xticks([-25,-20,-15,-10,-5,0])
    h(.305,'Как считали')
    t(.267,'Для каждой записи восемь раз меняли разбиение треков на группы. В пяти записях\nвыигрыш сохранился во всех восьми повторах. На летней FoMo выиграли шесть раз,\nна Rosario четыре. Все семь записей получили одинаковый вес в итоговом проценте.',11)
    h(.164,'Пределы проверки')
    t(.126,'На CPU повторили обработку сохранённых треков KLT, оптимизацию окна и публикацию\nпоз. На каждый вариант приходится 8 156 сопоставлений с эталоном. Совмещение\nжёсткое, без подгонки масштаба. Вариант выбрали после сравнения на этих же данных.',10.6)
    finish()

    page(2,'Два разных способа исправить шаг','Метод')
    h(.844,'Разброс между группами управляет весом')
    t(.803,'Делим треки на четыре группы. Каждая даёт свою оценку движения. Если группы\nсильно расходятся, снижаем доверие к визуальному измерению в оптимизаторе.\nВеса инерциальных ограничений меняем по быстрым колебаниям датчиков.')
    h(.693,'Общая ошибка меняет саму длину шага')
    t(.651,'Если все группы занижают путь на 5%, их оценки могут совпасть. Проверяем, как\nдвижение точек зависит от глубины. В приближении малой ошибки одновременно\nподбираем относительное изменение шага s и сдвиг диспаратности c в пикселях.',11.1)
    t(.546,r'$y_i\simeq U_i\,s+V_i\,c+\varepsilon_i$',16,blue)
    t(.487,'Для точки i вектор y — расхождение измеренного и расчётного смещения в кадре.\nВектор U показывает, как его меняет масштаб движения, V — как его меняет ошибка\nдиспаратности. Для разделения нужны параллакс и точки на разных расстояниях.',11.1)
    h(.375,'Как поправка попадает в TWIG')
    t(.333,'Берём медиану s за последние 10 секунд. Если исходная стереопоправка равна нулю,\nпробуем новую. Если знаки совпадают, выбираем большую по модулю. При конфликте\nоставляем исходную. Ограничиваем поправку ±20%.',11.1)
    t(.236,'Затем исходный алгоритм проверяет знак по изменению скорости и интегралу\nускорения. При согласии часть поправки задаёт ожидаемую длину шага в окне.\nСмещение камеры относительно корпуса остаётся в метрах.',11.1)
    t(.125,'Полная замена прежнего механизма дала на Sand 5,51 м против исходных 3,18 м.\nПоэтому модель проверяли как дополнение к действующей коррекции. Калибровку стереопары\nи опорную поправку +1,5 пикселя на M3ED сохранили.',10,gray)
    finish()

    page(3,'На Sand среднее и крупные ошибки расходятся','Выбор варианта')
    t(.845,'Поправка через диспаратность даёт меньший выигрыш по семи записям.\nНа Sand она снижает и APE, и 95-й процентиль ошибки положения.',12,green,True)
    h(.759,'Изменение APE относительно TWIG strict, %')
    ax=fig.add_axes([.232,.443,.665,.235])
    for i,(a,label,c) in enumerate([(x,'Через длину шага',green),(v,'Через диспаратность',blue)]):
        ax.barh(y+(i-.5)*.37,a,height=.34,color=c,label=label)
    style(ax,(-22,2.7));ax.set_xticks([-20,-15,-10,-5,0]);ax.legend(loc='lower left',bbox_to_anchor=(-.05,1.005),frameon=False,ncol=2,fontsize=9.9)
    h(.377,'Ошибки на Sand, м')
    ax=fig.add_axes([.228,.182,.66,.132])
    for i,(label,a,c) in enumerate([('TWIG strict',[3.178825,4.558887],gray),('Длина шага',[2.965086,4.910636],green),('Диспаратность',[2.904578,4.369807],blue)]):
        yy=np.arange(2)+(i-1)*.25
        ax.barh(yy,a,.21,color=c,label=label)
        for y1,x1 in zip(yy,a):ax.text(x1+.07,y1,fmt(x1,3),color=c,fontsize=9.4,va='center',fontweight='bold')
    ax.set_yticks([0,1],['APE','95-й процентиль']);ax.invert_yaxis();ax.set_xticks([]);ax.set_xlim(0,5.72);ax.tick_params(length=0,pad=7)
    ax.legend(loc='lower left',bbox_to_anchor=(-.06,1.015),frameon=False,ncol=3,fontsize=9.7)
    t(.135,'Во втором варианте оцениваем устойчивый сдвиг диспаратности, вычитаем запас на шум\nи переводим остаток в поправку длины с учётом геометрии точек. В среднем APE снизился\nна 4,93%, на зимней FoMo — на 6,41%.',10.6)
    finish()

    page(4,'Что ещё мешает отделить шум от смещения','Проверки')
    h(.844,'Проверка с известными ошибками')
    t(.805,'В 2 807 пригодных тройках кадров искусственно меняли длину шага и диспаратность.\nСравнивали изменение оценки с ожидаемой компенсацией. При уменьшении шага\nна 5% для его восстановления нужно добавить 5,26%.',11.1)
    t(.698,'Медианное изменение оценки длины шага, %',12.1,navy,True)
    ax=fig.add_axes([.36,.496,.545,.166])
    vals=[5.2334,-.0243,5.2038,-4.8254]
    labels=['Шаг короче на 5%','Сдвиг +0,5 пикселя','Обе ошибки вместе','Шум 0,5 пикселя']
    for i,pct in enumerate(vals):
        c=blue if i<3 else rust
        ax.barh(i,pct,color=c,height=.51)
        ax.text(pct+(.18 if pct>=0 else -.18),i,('+' if pct>=0 else '−')+fmt(abs(pct)),ha='left' if pct>=0 else 'right',va='center',color=c,fontsize=10,fontweight='bold')
    ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(-7,7.5);ax.set_xticks([]);ax.axvline(0,color=gray,lw=.8);ax.tick_params(length=0,pad=7)
    t(.463,'Шум с нулевым средним вызвал ложную поправку −4,83%. Диспаратность входит\nи в остаток, и в коэффициент при длине шага. Обратная регрессия уменьшила сдвиг\nдо +0,31%, но на реальной Sand дала APE 7,69 м без адаптации весов.',10.9)
    h(.349,'Сравнение с простой постоянной поправкой')
    t(.307,'Без изменения весов дополнительная оценка длины шага снизила APE в среднем\nна 5,78%. С постоянной подсказкой +1% получили снижение на 2,60%, с +2% —\nна 2,99%, с +5% — рост на 4,82%. Во всех случаях сохранили проверку по IMU.',10.9)
    h(.197,'При повторном старте внутри записи')
    t(.155,'Сбросили историю стерео и оптимизатора на 25%, 50% и 75% каждой записи. Вариант\nс поправкой длины и адаптацией весов выиграл в 17 из 21 сравнения. Худший случай —\nрост APE на 9,95% при старте с последней четверти Sand. Использовали одно разбиение.',10.6)
    t(.078,'Следующая проверка — новые поездки с фиксированными параметрами. Рабочий TWIG не изменён.',9.6,gray)
    finish()
