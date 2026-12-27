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
def rows(name):return list(csv.DictReader((d/name).open()))
scores={(x['ds'],x['variant']):x for x in rows('results.csv')}
def val(ds,key,metric='ape_m'):return float(scores[ds,key][metric])
names={'m3ed':'M3ED','winter':'FoMo зима','summer':'FoMo лето','garden':'ROVER Garden','park':'ROVER Park','rosario':'Rosario'}
pdf=PdfPages(d/'twig-geometry.pdf')
page(1,'Связь ошибок треков','Соседние точки чаще ошибаются вместе','M3ED, фрагмент 23,52 с. Выбираем точку, отклонённую от эталонной эпиполярной линии более чем на 2 пикселя.')
txt(.055,.733,'Где встречаются такие отклонения',14,navy,True)
x=np.load(d/'spatial.npz')
from matplotlib.colors import LinearSegmentedColormap
def hist(mask):
    return np.histogram2d(x['ys'][mask],x['xs'][mask],bins=(10,16),range=((0,400),(0,640)))[0]
n=hist(x['error']>=0)
p=100*hist(x['error']>2)/np.maximum(n,1)
a=fig.add_axes([.055,.365,.424,.326])
cm=LinearSegmentedColormap.from_list('freq',['#deeff5',sky,blue,navy])
im=a.imshow(np.ma.masked_where(n<20,p),cmap=cm,vmin=0,vmax=50,interpolation='nearest')
a.set_xticks([]);a.set_yticks([])
cb=fig.colorbar(im,cax=fig.add_axes([.113,.321,.309,.016]),orientation='horizontal',ticks=[0,10,20,30,40,50])
cb.ax.set_xticklabels(['0%','10%','20%','30%','40%','≥50%'])
txt(.055,.241,'Доля отклонений по координате в исходном кадре.\nЯчейка 40 × 40 пикселей. Белые участки содержат\nменьше 20 наблюдений.',11.4)
txt(.53,.733,'Если вблизи уже есть ошибка',14,navy,True)
txt(.53,.674,'Доля отклонений выше 2 пикселей, %',11.5,muted)
sig=[r for r in rows('spatial.csv') if r['position']=='source' and r['threshold_px']=='2']
yy=np.arange(3)
a=fig.add_axes([.603,.412,.325,.226])
for j,(key,c) in enumerate([('p_near',red),('p_control',sky)]):
    v=[100*float(r[key]) for r in sig]
    y=yy+.334*j
    a.barh(y,v,height=.285,color=c)
    for u,z in zip(v,y):a.text(u+1,z,fmt(u,1),va='center',fontsize=10)
a.set_xlim(0,72);a.set_xticks([]);a.set_yticks(yy+.167,['20 пкс','40 пкс','80 пкс']);a.invert_yaxis()
txt(.53,.38,'Ближайшая точка в радиусе',10.7,red,True)
txt(.53,.341,'Более дальние точки с похожим весом',10.7,blue,True)
txt(.53,.269,'Для 20 пикселей нашлось 937 сравнений. Разница\nсоставила 27,5 процентного пункта. Возможны\nобщие ошибки геометрии, синхронизации, движения\nобъектов и самого трекера.',11.1)
end('01-spatial','Сопоставляем точки одной пары кадров из одной группы по весу q. Наблюдения повторяются. Отклонение вдоль линии этот тест не видит.')

page(2,'Эксперимент','Что проверяет геометрия','Сравниваем, как меняется чувствительность визуальных измерений к переносу камеры при отсечении треков.')
for j,(title,equation,caption) in enumerate([
('Два варианта веса',r'$w^{soft}_i=q_i,\quad w^{hard}_i=\mathbf{1}[q_i\geq 0.85]$','Чем стабильнее прошлые оценки трека, тем выше q.\nВеса группы движения и функция потерь остаются в обоих вариантах.'),
('Информация о переносе',r'$S=H_{tt}-H_{tu}H_{uu}^{\dagger}H_{ut}$','Берём последнюю позу, предыдущие фиксируем. Исключаем\nобратные глубины и вращение. В этой оценке нет гироскопа.'),
('Самое слабое направление',r'$r=\min_{v\ne0}\frac{v^T S_{hard}v}{v^T S_{soft}v}$','Если r ниже 0,90, частично восстанавливаем мягкий вес.\nПри вырожденной исходной матрице оставляем q.'),
('Смешивание весов',r'$w=(1-\alpha)w^{hard}+\alpha w^{soft}$','При r < 0,90 берём α = (0,90 − r) / (1 − r). Иначе α = 0.\nВо время поиска длины шага веса фиксированы.')]):
    y=.735-.139*j
    txt(.055,y,title,13.2,blue,True);txt(.055,y-.05,equation,14)
    txt(.431,y-.012,caption,11.3)
txt(.055,.154,'Эта проверка оценивает возможную потерю информации. Согласованное смещение точек может её пройти.',11.7,navy,True)
end('02-method','Проверка действует во втором решателе TWIG. Первый задаёт ориентацию. Эталон используется только при оценке результатов.')

page(3,'Ошибка траектории','Геометрическая проверка не дала общего выигрыша','APE в метрах после жёсткого совмещения. Меньше — лучше. У каждого графика своя шкала от нуля.')
for j,k in enumerate(names):
    x=.06+(j%2)*.469
    y=.744-.208*(j//2)
    txt(x,y,names[k],13,navy,True)
    bars([x+.124,y-.166,.266,.121],['Вес q','Порог 0,85','Геометрия','По условию'],[val(k,m) for m in ['shared','gate85','geometry','sparse']],[muted,sky,blue,teal],4)
end('03-ape','Вариант «По условию» применяет геометрию, когда порог затрагивает хотя бы 10% свежих наблюдений. В остальных случаях остаётся q.')

page(4,'Проверка гипотезы','Сигнал о потере информации мало помог на M3ED',
     'На M3ED сравнили случаи, когда порог 0,85 дал большую ошибку длины шага, чем линейный вес q.')
txt(.055,.739,'Доля таких шагов на M3ED, %',14,navy,True)
bars([.223,.495,.265,.182],['Есть сигнал','Нет сигнала'],[47.5,49.3],[blue,muted],1)
txt(.055,.435,'В 280 обновлениях проверка обнаружила потерю\nинформации, в 215 не обнаружила. Сравнение\nкасается шага между соседними обновлениями.\nПредыстория у решателей различается.',11.8)
block(.055,.25,'Контроль по сумме весов','Если следить только за суммой, APE на M3ED\nсоставляет 1,808 м. С геометрией — 1,831 м.\nПри фиксированном пороге — 1,809 м.')
block(.535,.734,'Скорость на RTX 5060 Ti','Полная проверка не успевала на четырёх\nзаписях. Условная укладывается в среднюю\nчастоту всех шести. На Park запас минимален\nпри 10,21 кадра/с и входе 10,00.')
block(.535,.49,'Что изменилось на M3ED','Условная проверка снизила APE с 1,9205\nдо 1,8326 м относительно q. На летнем FoMo\nона ни разу не включилась.')
block(.535,.297,'Следующий эксперимент','При одинаковом числе точек и доле выбросов\nсравнить независимое смещение с общим для\nсоседних точек. Проверить, помогает ли модель\nобщей ошибки на новых маршрутах.')
end('04-interpretation','Все записи использовались в разработке. Средняя скорость относится к подготовленным потокам. На M3ED подан каждый третий кадр.')
pdf.close()
