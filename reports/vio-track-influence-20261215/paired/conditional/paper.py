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
        "15.12.2026     /     " + str(num).zfill(2),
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


def block(x, y, head, body):
    txt(x, y, head, 14, blue, True)
    txt(x, y - 0.05, body, 12.2)


def bars(box, keys, values, colors, n=3):
    ax = fig.add_axes(box)
    y = np.arange(len(keys))
    ax.barh(y, values, color=colors, height=0.58)
    ax.set_yticks(y, keys)
    mx = max(values)
    ax.set_xlim(0, mx * 1.35)
    ax.invert_yaxis()
    ax.set_xticks([])
    for j, val in enumerate(values):
        ax.text(
            val + 0.025 * mx,
            j,
            fmt(val, n),
            ha="left",
            va="center",
            color=navy,
            fontsize=11,
        )
    return ax

import csv
def rows(file):
    return list(csv.DictReader((d/file).open()))
scores={(x['ds'],x['variant']):x for x in rows('summary.csv')}
gains={(x['ds'],x['baseline'],x['candidate'],x['duration']):x for x in rows('effects.csv')}
def val(k,metric='ape_m',ds='m3ed'):
    return float(scores[ds,k][metric])
def gain(a,b,ds='m3ed',dur='2s'):
    return gains[ds,a,b,dur]
unit='local-unit-schur'
pix='local-pixel-schur'
pool='local-pooled-schur'
names={'m3ed':'M3ED','winter':'FoMo зима','summer':'FoMo лето','garden':'ROVER Garden','park':'ROVER Park','rosario':'Rosario'}
def hline(x1,x2,y,col=light):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,lw=1,color=col))

pdf=PdfPages(d/'twig-conditional.pdf')
page(1,'Проверка модели','Когда неопределённость трека помогает',
     'На M3ED точнее получается длина перемещения. По абсолютной ошибке траектории вклад весов скромнее.')
txt(.055,.737,'Ошибка длины перемещения за 2,04 с',15,navy,True)
txt(.055,.69,'Среднее абсолютное отклонение от эталона, см',11,muted)
keys=['full','base',unit,pix,pool]
labels=['Balanced','Без разброса','+ шаг без весов','+ разброс точки','+ история трека']
bars([.218,.29,.34,.36],labels,[val(k,'mean_2s_mm')/10 for k in keys],[blue,muted,sky,teal,teal],2)
txt(.583,.737,'Что дало улучшение',15,navy,True)
for j,(a,b,cap) in enumerate([('base',unit,'Дополнительное уточнение положения'),(unit,pix,'Разброс оценок на одном кадре'),(pix,pool,'Общий вес наблюдений одного трека')]):
    y=.658-.125*j
    txt(.584,y,fmt(float(gain(a,b)['gain_mm'])/10,2)+' см',19,teal if j else blue,True)
    txt(.584,y-.053,cap,11.3)
hline(.055,.946,.263)
txt(.055,.234,'Ошибка всей траектории (APE)',13,navy,True)
txt(.055,.18,'У Balanced она составила 2,087 м. После уточнения без весов — 1,995 м, с обоими видами весов — 1,987 м.\nВклад весов при одинаковом числе шагов составляет 8 мм. Для выбора версии важны и остальные маршруты.',12.1)
end('01-outcome','M3ED  •  993 позы, 975 перекрывающихся интервалов. Столбцы с плюсом добавляют изменения к строке выше. Группы движения включены.')

page(2,'Причина и решение','Для последнего кадра пока есть одна оценка',
     'CoTracker3 повторно оценивает координаты старых точек, когда получает следующие кадры.')
a=fig.add_axes([.055,.415,.478,.315]);a.axis('off');a.set_xlim(-2.2,9);a.set_ylim(-1.3,3.8)
for row,stop in enumerate([4,6,8]):
    y=2.7-row*1.14
    a.text(-.7,y,['k − 4','k − 2','k'][row],ha='right',va='center',color=muted)
    a.plot([0,stop],[y,y],color=light,lw=2,zorder=1)
    for i in range(stop+1):
        a.scatter(i,y,s=120 if i in (4,8) else 42,color=teal if i==4 else red if i==8 else sky,zorder=2)
a.text(4,-.23,'3 оценки',ha='center',color=teal,weight='bold')
a.text(8,-.23,'1 оценка',ha='center',color=red,weight='bold')
a.annotate('',(8,-.85),(0,-.85),arrowprops=dict(arrowstyle='->',color=muted))
a.text(4,-1.06,'Время кадра',va='top',ha='center',fontsize=10,color=muted)
txt(.055,.745,'Одна точка в трёх окнах трекера',14,navy,True)
block(.557,.745,'Как это меняет решение','На M3ED в 52 проверенных шагах решателя\nразброс менял вклад в перенос более чем\nна 10% у 25,9% наблюдений. На последнем\nкадре — у 0 из 13 545 наблюдений.')
block(.557,.49,'Что переносим на новый кадр','Используем прошлую устойчивость трека.\nПоворот и смещение гироскопа остаются\nтакими, как их оценил основной граф.')
hline(.055,.946,.298)
txt(.055,.259,'Как избежать накопления ошибки',14,navy,True)
txt(.055,.201,'Для текущего окна берём разность поправок к последней и опорной позам. Через два кадра считаем её заново.\nПри суммировании поправок к каждому свежему шагу ошибка APE на M3ED достигала 22,52 м.',12.1)
end('02-mechanism','В подсчёт входят повторные появления факторов в окнах. Измеряется изменение градиента до исключения глубины. Рисунок схематичный.')

page(3,'Модель','Как вычисляем поправку к положению',
     'Один вызов трекера на окно. Основной граф использует группы движения и устойчивую функцию потерь.')
for j,(title,formula,desc) in enumerate([
('Разброс одной точки',r'$C_{it}=I+S_{it}$','S — ковариация оценок положения точки на кадре.\nПри одной оценке S = 0. Веса зависят и от направления разброса.'),
('Надёжность трека',r'$q_i=\frac{1+\sum_{t}\left(1+\mathrm{tr}(S_{it})/2\right)^{-1}}{1+N_i}$','Используем N наблюдений с повторными оценками.\nПри N = 0 вес равен 1. Умножаем вес фактора на qᵢ.'),
('Уточнение переноса',r'$(H_{pp}-E H_{dd}^{-1} E^T+D)\,x=b_p-E H_{dd}^{-1} b_d$','Исключаем обратные глубины d из линейной системы.\nE связывает глубину и перенос. D стабилизирует решение.'),
('Выход на кадре k',r'$p^{out}_k=p_k+\Delta p_k-\Delta p_{k-8}$','Переводим x в поправки центров камер в общей системе.\nРазность берём из одного решения. В начале ограничиваем\nокно первой опубликованной позой.')]):
    y=.746-.16*j
    txt(.055,y,title,13.4,blue,True)
    txt(.055,y-.053,formula,14.4)
    txt(.456,y-.015,desc,11.3)
    if j<3:hline(.055,.946,y-.132)
end('03-model','Окно трекера содержит 10 кадров, шаг равен 2. Поэтому опора отстоит на 8 кадров. В общем графе поза, глубина и смещение гироскопа не перезаписываются.')

page(4,'Парная проверка','Где история трека меняет результат',
     'Оба варианта уточняют положение один раз. Различаются только веса, заданные по истории наблюдений.')
txt(.055,.74,'M3ED. Выигрыш по длине перемещения, мм',13.5,navy,True)
txt(.56,.74,'Остальные записи. Интервал около 2 с',13.5,navy,True)
def intervals(box,labels,records):
    ax=fig.add_axes(box)
    ax.axvline(0,color=light,lw=1.5)
    x=np.arange(len(labels))
    def vec(k):return np.array([float(r[k]) for r in records])
    v=vec('gain_mm')
    ax.errorbar(v,x,xerr=[v-vec('low_mm'),vec('high_mm')-v],fmt='o',color=teal,ms=6,capsize=3,lw=1.8)
    ax.set_yticks(x,labels);ax.set_ylim(len(labels)-.5,-.5)
    ax.tick_params(labelsize=10.4)
    for r,y in zip(records,x):
        ax.text(1.02,y,fmt(float(r['gain_mm']),2),transform=ax.get_yaxis_transform(),va='center',ha='left',size=10.6,color=navy)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: str(f'{x:g}').replace('.',',')))
    ax.set_xlabel('Уменьшение ошибки, мм',fontsize=10,labelpad=8)
intervals([.146,.396,.291,.277],['0,12 с','0,48 с','2,04 с','5,04 с','9,96 с'],[gain(unit,pool,dur=s) for s in ['frame','05s','2s','5s','10s']])
intervals([.69,.396,.204,.277],[names[k] for k in list(names)[1:]],[gain(unit,pool,ds=k) for k in list(names)[1:]])
hline(.055,.946,.279)
block(.055,.247,'12 из 12 участков M3ED','На каждом десятисекундном участке стала точнее\nдлина шага за 2,04 с. Средняя ошибка всего вектора\nперемещения уменьшилась на 10,4 мм.')
block(.547,.247,'Что означают отрезки','Повторная выборка участков даёт диапазон\nот 8,1 до 18,5 мм для шага за 2,04 с на M3ED.\nОн описывает изменчивость внутри записи.')
end('04-paired','Шкалы графиков различаются. Отрезки показывают квантили 2,5% и 97,5% по 5 000 выборкам блоков. Соседние интервалы перекрываются.')

page(5,'Контроль с перестановками','Помогает ли вес именно своего трека?',
     'Меняем местами веса сопоставимых треков. Координаты и геометрия входных точек сохраняются.')
txt(.055,.742,'Один граф',15,blue,True)
txt(.055,.686,'M3ED  /  ошибка длины за 2,04 с, см',11.7,muted)
def perm_mean(key):
    return np.mean([val('local-'+key+str(j),'mean_2s_mm') for j in range(4)])/10
bars([.22,.42,.248,.232],['Без весов','Чужие C и q','Чужой q','Свои C и q'],[val(unit,'mean_2s_mm')/10,perm_mean('joint'),perm_mean('scalar'),val('local-own','mean_2s_mm')/10],[sky,muted,muted,teal],2)
txt(.055,.36,'Эффект привязки q к своему треку',12.1,navy,True)
txt(.055,.308,'Выигрыш в среднем 6,1 мм на M3ED и 0,26 мм\nна зимнем FoMo. Для каждого варианта сделали\nчетыре перестановки. У всех один и тот же\nисходный граф.',11.6)
txt(.543,.742,'Два решателя',15,blue,True)
txt(.543,.686,'M3ED  /  ошибка траектории APE, м',11.7,muted)
bars([.686,.42,.255,.232],['Только C','Чужой q, № 1','Чужой q, № 2','Свой q'],[val(k) for k in ['sharedpixel','sharedperm0','sharedperm1','shared']],[sky,muted,muted,teal],4)
txt(.543,.36,'Привязка q даёт ещё около 3,4 см',12.1,navy,True)
txt(.543,.308,'Часть эффекта сохраняется с чужими весами.\nИстория своего трека улучшает и оценку длины\nперемещения за 2,04 с — ещё на 2,3 см.\nПроверены две перестановки на M3ED.',11.6)
end('05-permutation','C задаёт разброс координат, q — вес всего трека. Для перестановки q совпадают кадр рождения и число наблюдений с уточнениями.')

page(6,'Два решателя','Один трекер, разные оценки движения',
     'Оба решателя видят те же точки, глубину и гироскоп. У каждого своя траектория и оценка смещения гироскопа.')
ax=fig.add_axes([.055,.43,.89,.316]);ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
def node(x,y,t,col):
    ax.text(x,y,t,ha='center',va='center',fontsize=12,color=col,weight='bold',linespacing=1.42,
        bbox=dict(boxstyle='round,pad=0.76',fc=col+'0D',ec=col,lw=1.1))
def arrow(x,y,a,b):
    ax.annotate('',(a,b),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=12,color=muted,lw=1.35))
node(.105,.5,'Общие треки\nи измерения',navy)
node(.433,.77,'Без разброса\nБерём поворот',blue)
node(.433,.23,'С весами C и q\nБерём шаг в корпусе',teal)
node(.838,.5,'Повернуть шаг\nи обновить позу',navy)
for y in (.77,.23):
    arrow(.178,.5,.344 if y>.5 else .323,y);arrow(.518 if y>.5 else .544,y,.745,.5)
txt(.055,.408,r'$p_{k+1}=p_k+R^A_k(R^B_k)^T(p^B_{k+1}-p^B_k),\qquad R_k=R^A_k$',17,navy,True)
txt(.055,.327,'A — первый решатель, B — второй. На каждом шаге используем только уже полученные позы.',11.7,muted)
hline(.055,.946,.272)
txt(.055,.24,'Что происходит на M3ED',13,blue,True)
txt(.055,.184,'У первого решателя APE равна 2,017 м, у второго — 2,521 м. Их сочетание даёт 1,9205 м при 9,76 кадра/с.\nВторой решатель лучше восстанавливает длину перемещения, но его ориентация ухудшает траекторию.',12.1)
end('06-architecture','Покадровая сборка проверена независимо по двум журналам поз. Этот эксперимент не определяет, какая часть ошибки вызвана гироскопом.')

page(7,'ROVER Park','На повороте важен момент поправки',
     'Около 196-й секунды решатели разошлись в ориентации. В момент длинного шага их оценки снова сблизились.')
from scipy.spatial.transform import Rotation
with np.load(d/'poses.npz') as data:
    A,B=[data['park_shared-'+k] for k in ('a','b')]
t=A[:,0]-A[0,0]
r=Rotation.from_quat(A[:,4:8])*Rotation.from_quat(B[:,4:8]).inv()
angle=np.rad2deg((r*r[0].inv()).magnitude())
dist=np.linalg.norm(np.diff(B[:,1:4],axis=0),axis=1)*100
clip=(t>=192)&(t<=199)
ix=int(np.argmax(angle))
assert 25<angle[ix]<26 and 32<dist[ix]<34
a=fig.add_axes([.104,.51,.44,.17])
a.plot(t[clip],angle[clip],c=blue,lw=2.3)
a.axvline(t[ix+1],ls='--',c=red,lw=1)
a.set_xlim(192,199);a.set_ylim(-1,30);a.set_xticks([]);a.set_yticks([0,10,20,30])
a.grid(axis='y',color=light)
txt(.055,.75,'Разница ориентаций, градусы',13,blue,True)
b=fig.add_axes([.104,.221,.44,.17])
b.bar(t[1:][clip[1:]],dist[clip[1:]],width=.082,color=teal)
b.axvline(t[ix+1],ls='--',c=red,lw=1)
b.set_xlim(192,199);b.set_xlabel('Время от начала записи, с',labelpad=7);b.set_yticks([0,10,20,30])
txt(.055,.452,'Длина шага второго решателя, см',13,teal,True)
block(.601,.74,'Что случилось','Перед шагом длиной 33 см оценки\nразличались на 25,7°. За один кадр\nрасхождение сократилось до 2°.')
block(.601,.538,'Как проверили','При выдаче шага обе новые ориентации\nуже доступны. В формуле заменили\nповороты в начале шага на конечные.')
block(.601,.335,'0,326 → 0,305 м APE','На остальных пяти записях APE\nизменилась менее чем на 0,4 мм.\nПроверка выполнена покадрово\nпо сохранённым выходам решателей.')
end('07-park','Пунктир указывает на конец шага. Разница поворотов показана относительно начального согласования. Эталон не участвует в поправке.')

endpoints={r['ds']:float(r['ape_end_m']) for r in rows('endpoint.csv') if r['variant']=='shared'}
page(8,'Сравнение на шести записях','Ошибка траектории после совмещения',
     'APE в метрах. Масштаб фиксирован. Меньшее значение лучше. У каждого графика своя шкала от нуля.')
for j,k in enumerate(names):
    x=.06+(j%2)*.469
    y=.744-.208*(j//2)
    txt(x,y,names[k],13,navy,True)
    bars([x+.124,y-.166,.266,.121],['Balanced','Один граф','Два, начало','Два, конец'],[val(m,ds=k) for m in ['full','bounded','shared']]+[endpoints[k]],[blue,sky,muted,teal],4)
end('08-results','«Два, конец» — пересчёт тех же двух потоков по ориентациям конца шага. Три остальные строки измерены в полном конвейере.')

page(9,'Вычисления и выводы','Хватает ли времени на обработку кадров?',
     'RTX 5060 Ti. В расчёт включены SuperPoint, CoTracker3, стереоглубина, оценка движения и обработка гироскопа.')
txt(.055,.734,'Скорость, кадров/с',14,navy,True)
ax=fig.add_axes([.185,.239,.346,.422])
for i,(k,label,c) in enumerate([('hz','Поток камеры',muted),('bounded','Один граф',sky),('shared','Два решателя',teal)]):
    h=np.array([val(k if k!='hz' else 'full','fps' if k!='hz' else 'hz',ds) for ds in names])
    y=np.arange(6)+(i-1)*.243
    ax.barh(y,h,height=.2,color=c,label=label)
    for v,z in zip(h,y):ax.text(v+.24,z,fmt(v,2),ha='left',va='center',fontsize=8.5)
ax.set_yticks(range(6),names.values());ax.set_xlim(0,16.3);ax.invert_yaxis();ax.set_xticks([])
ax.legend(loc='upper left',bbox_to_anchor=(-.39,-.035),ncol=3,fontsize=9.6,frameon=False,handlelength=1.2)
block(.576,.742,'Небольшой запас на Park','У двух решателей 10,26 кадра/с при входе\n10,00. Пропускной способности в среднем\nхватает. Задержку при работе с реальной\nкамерой ещё нужно проверить.')
block(.576,.502,'Пик памяти PyTorch','Один граф — до 1 091 МиБ. Два решателя —\nдо 1 099 МиБ. Трекер у них общий.')
block(.576,.326,'Решение для следующего теста','Сохраняем Balanced как основной вариант.\nДва решателя с поворотом конца шага стоит\nпроверить на новом маршруте и на Scout.\nДля точности коротких шагов на M3ED\nвпереди вариант с одним графом.')
end('09-resources','Подготовленные потоки. У M3ED взят каждый третий кадр. Замеры двух решателей относятся к варианту с поворотом начала шага.')
pdf.close()
