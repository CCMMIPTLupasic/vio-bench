"""Generate a short research note with vector figures."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

d = Path(__file__).parent


def read(n):
    return json.loads((d / (n + ".json")).read_text())


navy = "#183449"
blue = "#196696"
sky = "#76b5d3"
red = "#b04d30"
gold = "#bd802a"
muted = "#536a78"
light = "#deeaef"
teal = "#087d75"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": muted,
        "text.color": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "ytick.color": muted,
        "xtick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def fmt(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def txt(x, y, s, size=13, c=navy, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        s,
        ha=ha,
        va="top",
        fontsize=size,
        color=c,
        fontweight="bold" if bold else "normal",
        linespacing=1.38,
    )


def page(num, section, title, sub):
    global fig
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    txt(0.054, 0.952, "TWIG-VIO     /     " + section.upper(), 10, blue, True)
    txt(
        0.946,
        0.952,
        "16.12.2026     /     " + str(num).zfill(2),
        10,
        muted,
        False,
        "right",
    )
    txt(0.054, 0.895, title, 24, navy, True)
    txt(0.055, 0.823, sub, 13, muted)


def end(name, note):
    fig.add_artist(
        Line2D(
            [0.055, 0.946], [0.092, 0.092], transform=fig.transFigure, lw=1, color=light
        )
    )
    txt(0.055, 0.072, note, 9.8, muted)
    fig.savefig(d / (name + ".svg"))
    pdf.savefig(fig)
    plt.close(fig)

import csv,zipfile,io
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from scipy.spatial.transform import Rotation
from overview import CASES,METHODS

def get(name):
 with open(d/(name+'.csv')) as f:
  return list(csv.DictReader(f))

def row(data,**terms):
 return next(r for r in data if all(r[k]==str(v) for k,v in terms.items()))

def block(x,y,head,body,size=12.4):
 txt(x,y,head,14,blue,True)
 txt(x,y-.05,body,size)

def chart(x,y,w,h,axis='y'):
 ax=fig.add_axes([x,y,w,h])
 ax.set_axisbelow(True)
 ax.grid(axis=axis,color=light,linewidth=.7)
 if axis=='y':ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:('%g'%x).replace('.',',')))
 if axis=='x':ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:('%g'%x).replace('.',',')))
 return ax

def columns(rect,labels,values,colors,n=2,maxy=None,size=12):
 ax=chart(*rect)
 u=np.arange(len(labels))
 b=ax.bar(u,values,width=.6,color=colors)
 ax.set_xticks(u,labels,fontsize=10.4)
 ax.set_ylim(0,maxy or max(values)*1.24)
 for x,v,c in zip(u,values,colors):
  ax.annotate(fmt(v,n),(x,v),xytext=(0,5),textcoords='offset points',ha='center',color=c,weight='bold',size=size)
 return ax

def legend(x,y,items,dx=.17):
 for j,(k,c) in enumerate(items):
  x0=x+dx*j
  fig.add_artist(Rectangle((x0,y-.015),.012,.013,transform=fig.transFigure,facecolor=c))
  txt(x0+.018,y+.001,k,10.6)

def multi(rect,names,series,colors,precision=1,maxy=None,size=10.7):
 ax=chart(*rect)
 n=len(series)
 x=np.arange(len(names));w=.78/n
 for j,vals in enumerate(series):
  a=x+(j-(n-1)*.5)*w
  ax.bar(a,vals,color=colors[j],width=w*.92)
  for xx,v in zip(a,vals):
   ax.annotate(fmt(v,precision),(xx,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=size,color=colors[j],weight='bold')
 ax.set_xticks(x,names,fontsize=11)
 ax.set_ylim(0,maxy or np.max(series)*1.22)
 return ax

R=get('results');O=get('overview');C=get('crossed');T=get('transfer')
A={(r['ds'],r['variant']):r for r in R}
def val(ds,mode,k='ape_m'):return float(A[ds,mode][k])
def pick(k,m='dualGuard'):return val('m3ed',m,k)
b,u,g,h=METHODS
M=['m3ed','sand','ponds']
N=['Tree Tunnel','Sand','Ponds']
names=dict(zip(CASES,['Tree Tunnel','ROVER Garden','ROVER Park','Rosario','FoMo лето','FoMo зима','Grass01','Grass02','Rough Road','Sand','Ponds']))
pdf=PdfPages(d/'twig-spatial.pdf',metadata={'Title':'TWIG-VIO. Коррелированные ошибки треков и масштаб','Author':'TWIG-VIO'})
starts=[f'warm{i:02d}Cal' for i in [0,1,2,9,10,19,20] if (f'warm{i:02d}Cal',h) in A]
page(1,'Итог','На Tree Tunnel один граф устойчивее двух','При семи вариантах разогрева один граф с условной поправкой уменьшает APE на 14,2–14,7% относительно Balanced.')
txt(.055,.733,'Штатный старт Tree Tunnel  ·  APE, м  ↓',13,navy,True)
columns([.079,.315,.40,.34],['Balanced','Один граф','Два графа'],[val('m3ed',k) for k in [b,g,h]],[muted,blue,teal],3)
txt(.055,.223,'993 позы с одинаковыми метками времени.\nМасштаб при совмещении с эталоном фиксирован.',11.7,muted)
block(.53,.73,'Почему одного старта мало','Два графа дают выигрыш 23% при штатном\nстарте. Если убрать из разогрева девять\nкадров, APE вырастает с 1,917 до 1,982 м.\nОдин граф на этом старте даёт 1,644 м.')
block(.53,.462,'Где эффект заканчивается','На Sand и Ponds сильнее влияет калибровка\nстереокамеры. На трёх новых RGB-D записях\nусловие для изменения весов ни разу\nне сработало.')
txt(.53,.218,'На Scout сравнить один граф с условной поправкой\nи исходный Balanced на одних и тех же записях.',11.2,teal,True)
end('01-main','APE — среднеквадратичная ошибка положения после жёсткого совмещения. Меньшее значение лучше. Семь стартов относятся к одной записи.')

page(2,'Наблюдения','Соседние точки часто ошибаются в одну сторону','Если точка отклонилась от эпиполярной линии более чем на 2 пикселя, как часто это происходит у её соседа?')
with np.load(d/'labelled.npz') as z:
 a=z['rows'];idx=(a[:,0]==843)&(a[:,1]==848)
 xy=a[idx,3:5];e=z['signed'][idx];delta=z['normal'][idx]*e[:,None];bad=abs(e)>2
txt(.055,.73,'Tree Tunnel  ·  кадры 843 → 848',13,navy,True)
ax=fig.add_axes([.055,.292,.441,.401])
ax.set_facecolor('#f3f7f9')
ax.set_xlim(0,640);ax.set_ylim(400,0);ax.set_aspect('equal')
ax.scatter(*xy[~bad].T,s=21,color=sky)
ax.scatter(*xy[bad].T,s=24,color=red)
ax.quiver(*xy[bad].T,*(delta[bad]*7).T,angles='xy',scale_units='xy',scale=1,width=.005,color=red)
ax.set_xticks([]);ax.set_yticks([])
txt(.055,.25,'Точки показаны в исходном кадре. Стрелки увеличены\nв 7 раз и показывают только поперечную составляющую\nотклонения во втором кадре. Выбран наглядный пример.',10.9,muted)
txt(.535,.73,'Доля отклонений выше порога, %',13,navy,True)
near=[row(get(('' if m=='m3ed' else m+'-')+'neighbors'),position='source',px=20,matching='q+location+flow',subset='all') for m in M]
legend(.535,.67,[('До 20 пикселей',red),('Дальше 20 пикселей',blue)],.185)
multi([.565,.316,.38,.29],N,[[float(v[k])*100 for v in near] for k in ('near','control')],[red,blue],1,73,10.7)
txt(.535,.245,'Контроль взят на той же паре кадров. Сопоставлены\nустойчивость трека, удаление от центра и величина\nдвижения в изображении.',11.1,muted)
end('02-pixels','Эпиполярная линия задаёт допустимые положения точки по эталонной позе камеры. Ошибка вдоль линии остаётся невидимой.')

page(3,'Проверка гипотезы','Общая ошибка сильнее сдвигает оценку движения','На сохранённых парах кадров сдвигаем 20% точек на 3 пикселя. Поворот, глубина и группа движения зафиксированы.')
L=get('local')
def impact(mask,shift,method):return float(row(L,px=3,mask=mask,shift=shift,method=method)['impact_mm'])
txt(.055,.735,'Изменение переноса, мм',13,navy,True)
columns([.081,.343,.383,.316],['Соседи\nвразнобой','Разбросаны\nвместе','Соседи\nвместе'],[impact(*x,'independent') for x in [('near','independent'),('far','common'),('near','common')]],[muted,blue,red],2,10)
txt(.532,.735,'Одинаковый сдвиг соседей, мм',13,navy,True)
columns([.56,.343,.386,.316],['Без связи','Связи\nперемешаны','С учётом\nсоседства'],[impact('near','common',x) for x in ['independent','shuffled','kernel']],[muted,blue,teal],2,10)
txt(.055,.216,'В первом и третьем столбцах испорчены одни и те же\nточки. Меняется только направление сдвига.',11.3)
txt(.532,.216,'Сравнение с собственным чистым выходом каждого\nрешателя измеряет чувствительность к помехе.',11.3)
end('03-stress','152 из 153 пар прошли общую инициализацию. На каждой паре 20 повторов, затем среднее по шести записям с равным весом.')

page(4,'Метод','Как меняется вклад каждого трека','На каждом обновлении графа проверяем, как меняются координаты точки при повторной оценке трекера.')
block(.055,.729,'1. Устойчивость уточнений','Для N наблюдений с повторными оценками\nберём разброс координат S в пикселях².\nПри отсутствии истории q = 1.',12)
txt(.058,.54,r'$q=\frac{1+\sum_{t=1}^{N}(1+\mathrm{tr}(S_t)/2)^{-1}}{1+N}$',18,navy)
block(.055,.38,'2. Когда включается поправка','Если у 10% или более активных наблюдений\nпоследнего кадра q < 0,85, меняем веса во всём\nокне до следующего обновления.',12)
block(.52,.729,'3. Вес в группе движения','Для каждой пары кадров считаем расстояние\nмежду точками в первом кадре. Чем плотнее\nгруппа, тем меньше множитель u.',12)
txt(.52,.54,r'$u_i=\left(1+\sum_{j\ne i}0.78\,m_j\, e^{-d_{ij}^{2}/(2\cdot 40^{2})}\right)^{-1}$',16)
txt(.52,.426,r"$m'_i=m_i u_i\,\frac{\sum_j m_j}{\sum_j m_j u_j}$",17)
txt(.52,.293,'Сумма исходных весов m сохраняется для пары\nкадров. Ковариация трека и робастная функция\nпотерь продолжают действовать.',12)
end('04-weights','q вычисляется по истории уточнений. Параметры пространственного ядра получены на начале Tree Tunnel. Порог задавался отдельно.')

page(5,'Разделение вкладов','Вклад ориентации при штатном старте Tree Tunnel','Для чистого сравнения во всех трёх вариантах справа фиксируем одни и те же шаги второго графа.')
block(.055,.73,'Граф A   ·   ориентация','Граф оценивает позы, глубины и смещение\nгироскопа. Условная поправка перераспределяет\nвеса соседних наблюдений.',11.8)
block(.055,.508,'Граф B   ·   шаг в координатах корпуса','В момент срабатывания того же условия\nисключаем наблюдения с q < 0,85. На выходе\nповорачиваем приращение из B в систему A.',11.8)
txt(.055,.276,r'$p_k=p_{k-1}+R^A_k(R^B_k)^\top(p^B_k-p^B_{k-1})$',16)
txt(.055,.195,'Оба поворота относятся к концу шага.',11.2,muted)
txt(.54,.73,'Tree Tunnel  ·  APE, м  ↓',13,navy,True)
cols=[float(row(C,ds='m3ed',A=k,B=h)['ape_m']) for k in ['dualUnit','dualShuffle',h]]
columns([.567,.342,.379,.32],['Исходные\nвеса','Случайная\nперестановка','По\nсоседству'],cols,[muted,blue,teal],3)
txt(.54,.218,'Без объединения A даёт 1,780 м, B — 3,747 м.\nЗамена A отдельным запуском даёт 1,608 м.',11.5,muted)
end('05-rotation','Контроль выполнен на сохранённых выходах. В полном двухграфовом прогоне с живым трекером получено 1,607 м.')

page(6,'Перенос','Условие защищает от ненужного изменения весов','Изменение APE относительно Balanced, %. Положительное значение соответствует снижению ошибки.')
order=['m3ed','garden','park','rosario','summer','winter','grass1','grass2','rough','sand','ponds']
legend(.055,.744,[('Всегда',muted),('По условию',blue),('Два графа',teal)],.163)
ax=chart(.195,.161,.50,.525,'x')
x=np.arange(len(order))
for j,(mode,color) in enumerate([(u,muted),(g,blue),(h,teal)]):
 values=[100*(1-val(ds,mode)/val(ds,b)) for ds in order]
 ax.barh(x+(j-1)*.24,values,height=.218,color=color)
ax.set_yticks(x,[names[k] for k in order],fontsize=10.4)
ax.axvline(0,color=navy,lw=.8);ax.set_xlim(-16,25);ax.set_ylim(len(x)-.5,-.5)
ax.set_xticks([-15,-10,-5,0,5,10,15,20,25])
txt(.738,.744,'Условие сработало',12.3,navy,True)
for i,ds in enumerate(order):
 y=.686-(i+.5)*.525/len(order)
 v=100*val(ds,g,'activated')
 fig.add_artist(Rectangle((.74,y-.006),.127,.012,transform=fig.transFigure,facecolor=light))
 fig.add_artist(Rectangle((.74,y-.006),v/100*.127,.012,transform=fig.transFigure,facecolor=blue))
 txt(.94,y+.012,fmt(v,1)+'%',10.4,navy,False,'right')
end('06-transfer','Для Sand и Ponds здесь исходное стерео. Для Tree Tunnel сохранена прежняя калибровка. Внутри записи все варианты получают одинаковый вход.')

page(7,'Зрение','Отклонение точки можно предсказать до оптимизации','Измеряем, насколько хорошо алгоритм отличает отклонения более 2 пикселей. ROC-AUC равна 0,5 при случайном выборе.')
txt(.055,.732,'Распознавание выбросов  ·  ROC-AUC  ↑',13,navy,True)
legend(.055,.671,[('История точки',muted),('+ геометрия и гироскоп',teal)],.175)
multi([.087,.282,.416,.335],N,[[float(row(T,ds=ds,method=mode,px=2)['auc']) for ds in M] for mode in ['individual','rays']],[muted,teal],3,1.1,10.2)
txt(.055,.2,'Параметры обучены на кадрах до 500-го Tree Tunnel.\nТест начинается с кадра 600. На Sand и Ponds дообучения нет.',10.35,muted)
block(.549,.73,'Какая информация добавлена','По угловой скорости компенсируем вращение.\nПо оставшимся смещениям оцениваем общую\nось движения. Проверяем расстояние каждой\nточки до предсказанной линии.',11.4)
block(.549,.469,'Почему APE может не измениться','На Tree Tunnel геометрическая проверка нашла\nещё 7,5% наблюдений с большим отклонением.\nНа них приходилось только 1,3% исходной суммы\nробастных весов свежих наблюдений.',11.4)
txt(.549,.203,'Мягкий вес дал 1,813 м против 1,809 м\nс одним порогом в прежней схеме.',11.4,teal,True)
end('07-classifier','Эталон определяет метку для проверки. При оценке признаков используются треки и IMU. Ошибки эталонной ориентации влияют на метку.')

page(8,'Зависимость ошибок','Соседство помогает описывать совместные ошибки','Слева проверяем, сохраняется ли связь после снятия общего движения. Справа измеряем точность оценки оси переноса.')
txt(.055,.734,'Доля отклонений после поправки, %',12.9,navy,True)
legend(.055,.67,[('До 20 пикселей',red),('20–80 пикселей',blue)],.185)
Z=get('detrend')
multi([.086,.329,.381,.269],N,[[100*float(row(Z,ds=ds,field='affine',max_px=80)[key]) for ds in M] for key in ['near','control']],[red,blue],1,None,10.3)
D=get('direction')
txt(.528,.734,'Ошибка оси с гироскопом, градусы  ↓',12.9,navy,True)
legend(.528,.67,[('Без связи',muted),('Модель',teal),('Перестановка',gold)],.132)
multi([.559,.329,.388,.269],N,[[float(row(D,ds=ds,method=mode,rotation='gyro')['mean']) for ds in M] for mode in ['diagonal','correlated','shuffle']],[muted,teal,gold],2,None,9.5)
txt(.055,.244,'На каждой паре кадров вычтено общее аффинное\nполе. Его оценка использует эталонные отклонения.\nЭто диагностика возможной общей ошибки позы.',11.2)
txt(.528,.244,'Ось измеряется с точностью до знака, без глубины.\nПерестановка сохраняет силу связей, но переносит\nих на другие пары треков.',11.2)
end('08-direction','В каждом тесте не менее 30 наблюдений на пару кадров. Справа использована полная матрица корреляций, в онлайн-графе — скалярные веса.')

V=np.load(d/'curves.npz')
page(9,'Траектория','Как накапливается ошибка на Tree Tunnel','После совмещения каждой траектории с эталоном измеряем расстояние между положениями в каждый момент.')
legend(.055,.733,[('Balanced',muted),('Один граф',blue),('Два графа',teal)],.15)
ax=chart(.095,.33,.833,.32)
for method,color in [(b,muted),(g,blue),(h,teal)]:
 q=V['m3ed_'+method]
 ax.plot(q[:,0],q[:,4],color=color,lw=1.5)
ax.set_xlim(q[0,0],q[-1,0]);ax.set_ylim(bottom=0);ax.set_xlabel('Время записи, с');ax.set_ylabel('Ошибка, м')
txt(.055,.213,'Средняя ошибка длины перемещения за 2,04 с снизилась с 284 до 205 мм. Выигрыш есть во всех 12 временных блоках.\nПри повторной выборке блоков интервал для разницы составил от 53 до 107 мм.',11.8)
end('09-trace','Перекрывающиеся интервалы объединены по времени начала в блоки по 10 с. Оценка относится к одной записи.')

if (d/'camera.csv').exists():
 camera=get('camera')
 page(10,'Стерео','Что меняет поправка стереодиспаратности','Историческая поправка Tree Tunnel включалась по хешу записи. Теперь проверяем её отдельно на той же модели камер.')
 legend(.055,.745,[('Эталон',navy),('Без поправки',red),('С поправкой +1,5 пикселя',teal)],.173)
 for j,ds in enumerate(['sand','ponds']):
  left=.055+.465*j
  cb=row(camera,ds=ds+'Cal',method=b)
  txt(left,.68,names[ds]+'  ·  APE, м     '+fmt(float(cb['raw_m']),2)+'  →  '+fmt(float(cb['ape_m']),2),13,navy,True)
  ax=fig.add_axes([left,.302,.42,.335])
  for key,color,style in [(ds+'_balanced',red,'-'),(ds+'Cal_balanced',teal,'-'),(ds+'_reference',navy,'--')]:
   v=V[key]
   ax.plot(v[:,1],v[:,3],ls=style,lw=1.7,color=color)
  ax.set_aspect('equal',adjustable='datalim');ax.grid(color=light,lw=.6)
  ax.tick_params(labelsize=9)
  txt(left,.24,'Длина пути, м    '+fmt(float(cb['before_distance_m']),0)+'  →  '+fmt(float(cb['distance_m']),0)+'    /    эталон '+fmt(float(cb['gt_distance_m']),0),11.2)
 txt(.055,.16,'Исправляем обратную глубину только у принятых стереоизмерений. Для RGB-D на Scout эта поправка неприменима.',11.3,teal,True)
 end('10-scale','Вид сверху в плоскости XZ эталона, метры. В обоих случаях используется Balanced. Эффект калибровки учитывается отдельно от весов треков.')

page(11,'Производительность','На RGB-D у двух графов почти нет запаса по скорости','Отношение скорости обработки к частоте подготовленной записи. При значении 1 средние частоты совпадают.')
legend(.055,.727,[('Один граф',blue),('Два графа',teal)],.16)
ax=chart(.178,.18,.38,.48,'x')
for j,(mode,color) in enumerate([(g,blue),(h,teal)]):
 ratio=[val(k,mode,'fps')/val(k,mode,'hz') for k in order]
 ax.barh(x+(j-.5)*.34,ratio,height=.30,color=color)
ax.set_yticks(x,[names[k] for k in order],fontsize=10)
ax.set_ylim(len(x)-.5,-.5);ax.axvline(1,lw=1.5,color=red,ls='--')
ax.set_xlim(0,3.35)
block(.612,.73,'RTX 5060 Ti  ·  RGB-D','Один граф обрабатывает 12,8–12,9 кадра/с.\nДва графа на Rough Road дают 9,90 кадра/с\nпри частоте входа 9,99.',11.2)
peak=lambda mode:max(val(ds,mode,'peak_mib') for ds in order)
block(.612,.49,'Что входит в замер','SuperPoint, CoTracker3, оценка позы и IMU.\nДля стереопар считаем глубину в потоке.\nМаксимум выделений PyTorch для двух\nграфов — '+str(round(peak(h)))+' МиБ.',11.2)
txt(.612,.221,'На Scout сначала измерить задержку от сенсора\nдо позы и проверить накопление очереди.',10.9,teal,True)
end('11-speed','Воспроизведение без пауз. Загрузка RGB-D из ROS и распаковка сообщений выполнены заранее. На бортовой RTX 4060 замеров нет.')
page(12,'Общая ошибка','Что объясняет результат случайной перестановки','Вместо связей только между соседями допускаем один общий двумерный сдвиг для всех точек пары кадров.')
Dc=get('direction_control')
txt(.055,.733,'Средняя ошибка оси движения, градусы  ↓',13,navy,True)
legend(.055,.67,[('Исходная оценка',muted),('Соседство',blue),('Общий сдвиг',teal)],.172)
multi([.087,.332,.463,.27],N,[[float(row(Dc,ds=ds,method=mode)['mean']) for ds in M] for mode in ['standard','correlated','global']],[muted,blue,teal],3,None,9.3)
txt(.055,.237,'Среднее по восьми случайным перестановкам связей\nсоставило 0,442°, 0,578° и 0,679° соответственно.',11.4)
block(.601,.73,'Модель двух общих координат','Строки N задают нормали эпиполярных\nлиний. Коэффициент ρ равен средней\nсиле связи всех разных точек пары.',11.2)
txt(.605,.519,r'$V=(1-\rho)I+\rho\,NN^\top$',17)
txt(.602,.43,'Для уточнения оси достаточно решить\nсистему из двух уравнений. Модель\nвведена после просмотра результата\nперестановки и требует проверки\nна других записях.',11.3)
end('12-common','Вращение задано интегралом показаний гироскопа. Ошибка оси измеряется без знака и не включает ошибку длины шага.')
page(13,'Пересчёт по сохранённым позам','Поправка направления чувствительна к масштабу','Направление берём по трекам за три кадра. Поворачиваем два новых шага на один и тот же угол, сохраняя их длины.')
replay=get('replay')
txt(.055,.732,'Изменение APE, см  ·  выше нуля хуже',13,navy,True)
legend(.055,.674,[('Balanced',muted),('Два графа',teal)],.154)
def diff(ds,m):
 v=row(replay,ds=ds,age=3,variant='common',source=m)
 return (float(v['ape_m'])-float(v['before_m']))*100
multi([.087,.33,.414,.272],N,[[diff(ds,k) for ds in M] for k in (b,h)],[muted,teal],1)
txt(.055,.235,'Со стереопоправкой +1,5 пикселя APE у Balanced\nуменьшилась на 4,4 см на Sand и 4,2 см на Ponds.\nНа Tree Tunnel прибавилось 3,4 см.',11.4)
block(.544,.733,'Что ограничили','Использовали не меньше 30 точек. Пропускали\nперемещения короче 10 см и расхождения\nнаправлений больше 10°. Знак оси определяли\nпо исходному перемещению камеры.',11.5)
block(.544,.452,'Что проверить дальше','Ввести общую двумерную ошибку кадра\nв совместную оптимизацию до получения позы.\nСравнить с отдельным шумом для каждой точки\nпри одинаковой силе визуальных факторов.',11.5)
end('13-replay','Пересчёт по трекам контрольной ветви. Для Sand и Ponds взято исходное стерео. Изменение APE рассчитано внутри каждой записи.')
warm=[f'warm{i:02d}Cal' for i in [0,1,2,9,10,19,20] if (f'warm{i:02d}Cal',h) in A]
if warm:
 page(14,'Чувствительность к старту','Как влияет число кадров до первой оценки','Меняем разогрев. Сохраняем 993 момента оценки, показания IMU и поправку стерео +1,5 пикселя.')
 legend(.055,.724,[('Balanced',muted),('Один граф',blue),('Два графа',teal)],.15)
 ax=chart(.095,.315,.58,.332)
 for i,(mode,color) in enumerate([(b,muted),(g,blue),(h,teal)]):
  z=[val(ds,mode) for ds in warm]
  ax.bar(np.arange(len(z))+(i-1)*.245,z,width=.227,color=color)
 ax.set_xticks(np.arange(len(warm)),[34-int(k[4:6]) for k in warm])
 ax.set_ylim(0,1.14*max(val(ds,mode) for ds in warm for mode in [b,g,h]))
 ax.set_ylabel('APE, м');ax.set_xlabel('Кадры разогрева')
 for level,mode,cap,col in [(.69,g,'Один граф',blue),(.465,h,'Два графа',teal)]:
  gains=np.array([100*(1-val(ds,mode)/val(ds,b)) for ds in warm])
  txt(.716,level,cap,12.5,navy,True)
  txt(.716,level-.046,str(int((gains>0).sum()))+' из '+str(len(gains))+' лучше',16,col,True)
  txt(.716,level-.107,'Снижение APE, %',10.7,muted)
  txt(.716,level-.146,fmt(gains.min(),1)+' … '+fmt(gains.max(),1),14,navy,True)
 txt(.055,.192,'Без явной поправки стерео пересборка того же потока дала 52,55 м у Balanced. После возврата поправки — 2,09 м.',11.4)
 end('14-warmup','Начала перекрываются. Проверка оценивает зависимость от разогрева на одной траектории, перенос на новые маршруты оценивается отдельно.')
if ('m3edRolling',h) in A:
 page(15,'Проверка масштаба','Можно ли вычислить поправку из самой записи?','Используем прошлые треки, гироскоп и диспаратность. Расписание рассчитано заранее и проверено вторым проходом.')
 txt(.055,.731,'Оценённая поправка, пиксели',13,navy,True)
 legend(.055,.67,[('Tree Tunnel',blue),('Sand',teal),('Ponds',gold)],.139)
 z=get('offsets')
 ax=chart(.091,.33,.365,.27)
 for ds,c in zip(M,[blue,teal,gold]):
  tab=[v for v in z if v['ds']==ds]
  ax.plot([int(v['stamp_ns'])*1.e-9 for v in tab],[float(v['px']) for v in tab],lw=1.6,color=c)
 ax.set_ylim(.3,1.9);ax.set_xlabel('Время, с')
 txt(.055,.207,'Медиана за 30 с с задержкой в 1 с. Пока собрано\nменьше 30 оценок, используем прежние +1,5 пикселя.',10.8)
 txt(.527,.731,'Balanced  ·  APE, м  ↓',13,navy,True)
 legend(.527,.67,[('Фиксированная',muted),('Из истории',teal)],.189)
 multi([.56,.33,.384,.268],N,[[val(ds,b) for ds in seq] for seq in [['m3ed','sandCal','pondsCal'],[k+'Rolling' for k in M]]],[muted,teal],2,None,10.05)
 txt(.528,.215,'На Sand и Ponds ошибка снизилась примерно на 40%.\nНа Tree Tunnel она выросла в 4,3 раза.',11.3)
 end('15-offset','Оценка поправки не использует эталон. Это поисковая проверка после просмотра ошибок. Время подготовки расписания не входит в FPS.')
if ('pondsCal',h) in A:
 page(16,'Вывод','Выигрыш при одной калибровке зависит от маршрута','Во всех записях M3ED поправка +1,5 пикселя. Внутри маршрута настройки IMU одинаковы для всех вариантов.')
 labels=['Balanced','Всегда','Условно','Два графа']
 legend(.055,.724,list(zip(labels,[muted,sky,blue,teal])),.158)
 for j,ds in enumerate(['m3ed','sandCal','pondsCal']):
  x0=.055+.309*j
  txt(x0,.642,N[j]+'  ·  APE, м',12.6,navy,True)
  a=columns([x0+.025,.344,.25,.24],['']*4,[val(ds,mode) for mode in METHODS],[muted,sky,blue,teal],3,None,9.3)
  a.tick_params(labelsize=9)
 txt(.055,.272,'На Sand и Ponds постоянное перераспределение весов уменьшило APE на 7 и 9 см. На FoMo летом оно ухудшило результат\nна 14%. Для выбора единого режима нужны новые маршруты с заранее зафиксированными настройками.',11.8)
 txt(.055,.162,'Для Scout первый шаг — синхронная запись RGB-D и IMU с независимым эталоном и замером задержки.',11.6,teal,True)
 end('16-summary','Исходный Balanced уже учитывает разброс уточнений трекера. Здесь измерен дополнительный эффект новых правил взвешивания.')
pdf.close()
