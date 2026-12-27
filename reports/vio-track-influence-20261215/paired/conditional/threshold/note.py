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
rows=list(csv.DictReader((d/'results.csv').open()))
def val(method,metric='ape_m',ds='m3ed'):
    return float(next(r[metric] for r in rows if r['variant']==method and r['ds']==ds))
pdf=PdfPages(d/'twig-threshold.pdf')
page(1,'Сила подавления','Как сильно снижать вес ненадёжных треков?',
     'M3ED. Меняем влияние трека во втором решателе. Первый по-прежнему даёт ориентацию. Ниже — лучше.')
from matplotlib.ticker import FuncFormatter
def curve(x,keys,labels,title,caption):
    txt(x,.742,title,15,blue,True)
    txt(x,.692,caption,11,muted)
    ax=fig.add_axes([x+.057,.386,.333,.244])
    v=np.array([val(k) for k in keys])
    a=np.argmin(v)
    u=np.arange(len(keys))
    ax.set_ylim(1.76,2.06)
    ax.set_yticks([1.8,1.9,2.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:fmt(x,1)))
    ax.set_xticks(u,labels)
    ax.tick_params(labelsize=9)
    ax.set_ylabel('APE, м',fontsize=10)
    ax.grid(axis='y',color=light)
    ax.axhline(val('shared'),ls='--',lw=1.2,c=muted)
    ax.plot(u,v,marker='o',ms=5,color=blue,lw=2)
    ax.scatter([u[a]],[v[a]],s=45,color=teal,zorder=3)
    ax.text(u[a],v[a]-.016,fmt(v[a]),ha='center',va='top',weight='bold',color=teal)
curve(.055,['shared']+['power'+str(j) for j in (2,4,8,16,32,64)],['1','2','4','8','16','32','64'],'Мягкий вес qᵖ','Показатель степени p')
curve(.532,['gate'+str(j) for j in (50,75,85,90,92,95,99)],['0,50','0,75','0,85','0,90','0,92','0,95','0,99'],'Пороговый вес','Ниже порога вклад трека равен нулю')
txt(.055,.316,'Пунктир — прежний линейный вес q, APE = 1,9205 м. По горизонтали показаны проверенные настройки.',10.7,muted)
block(.055,.247,'Что измеряет q','Это согласованность прошлых оценок трека.\nПри q = 0,90 мягкая схема q⁸ оставляет 43% веса.\nПорог 0,85 сохраняет такое наблюдение целиком.')
block(.53,.247,'При пороге 0,85','Нулевой вес у 11,9% свежих наблюдений.\nОшибка длины перемещения за 2,04 с снизилась\nс 25,48 до 20,26 см. При пороге 0,99 она 41,78 см.')
end('01-strength','Каждый вариант использует один трекер и два решателя. Группы движения, робастная функция потерь и ковариация координат сохраняются.')

page(2,'Контроль на M3ED','Порог работает лучше с историей своего трека',
     'Для контроля перенесли веса между треками одинакового возраста с одинаковым числом повторных наблюдений.')
txt(.055,.733,'Ошибка траектории, м',14,blue,True)
txt(.545,.733,'Ошибка длины за 2,04 с, см',14,blue,True)
keys=['shared','gateA85','gateB85','gate85']
labels=['Вес q','Чужой q, № 1','Чужой q, № 2','Свой q']
for j,metric in enumerate(['ape_m','length_mm']):
    bars([.19+.48*j,.405,.28,.272],labels,[val(k,metric)/(10 if j else 1) for k in keys],[blue,muted,muted,teal],2 if j else 4)
txt(.055,.355,'Во всех трёх нижних строках порог равен 0,85. В верхней строке использован исходный мягкий вес.',11.4,muted)
block(.055,.277,'Граница интерпретации','При своём q выключается 11,9% наблюдений\nпоследнего кадра, при чужом — около 14,3%.\nОбмен весами влияет и на число опор. Две\nперестановки дают ориентир для этой записи.')
block(.535,.277,'Откуда берётся выигрыш','У второго решателя самого по себе APE 3,77 м.\nЕго короткие шаги точнее, но для траектории\nважна ориентация первого решателя. После\nобъединения APE равна 1,81 м.')
end('02-check','Для q ≥ 0,85 сохраняется вес основного движения. В противном случае вклад в шаг второго решателя обнуляется. Трекер продолжает работу.')

page(3,'Что измеряется','Высокий вес ещё не гарантирует точность',
     'Фрагмент M3ED, 21 634 наблюдения. Проверяем последнюю координату точки в момент поступления кадра.')
sig=list(csv.DictReader((d/'signals.csv').open()))
txt(.055,.736,'Доля отклонений свыше 2 пикселей',14,navy,True)
labels=[fmt(float(v['lo']),2)+' – '+fmt(float(v['hi']),2) for v in sig]
bars([.19,.305,.315,.374],labels,[float(v['gt_error_gt_2px'])*100 for v in sig],[blue]*4+[teal]*3,1)
txt(.055,.272,'Слева интервал q. Значения у столбцов в процентах.',10.7,muted)
txt(.055,.211,'Эталон даёт линию возможных положений точки.\nОтступ от линии не видит ошибку вдоль неё.',11.8)
block(.536,.739,'Откуда берётся вес','Сравниваем повторные оценки одной точки\nна прошлых кадрах. Чем больше разброс,\nтем меньше q. Без повторных оценок q = 1.')
block(.536,.506,'Почему нет порога в пикселях','Если все уточнения одинаково смещены,\nих разброс не изменится. Даже крупная\nошибка тогда может получить высокий вес.')
block(.536,.281,'Локальная проверка на шести записях','Сдвигали четверть точек на 1–20 пикселей.\nПересчёт переноса с фиксированным\nповоротом не выявил устойчивого выигрыша\nот одной ковариации координат.')
end('03-signal','Здесь окно трекера равно 12 кадрам, в проверках траектории — 10. История оценивается по доступным данным. Эталон служит только проверке.')

names={'m3ed':'M3ED','winter':'FoMo зима','summer':'FoMo лето','garden':'ROVER Garden','park':'ROVER Park','rosario':'Rosario'}
page(4,'Перенос на другие записи','Единого выигрышного порога пока нет',
     'Ошибка траектории APE, м. В каждом графике своя шкала от нуля. Параметры одинаковы на всех шести записях.')
for j,k in enumerate(names):
    x=.06+(j%2)*.469
    y=.744-.208*(j//2)
    txt(x,y,names[k],13,navy,True)
    bars([x+.124,y-.166,.266,.121],['Вес q','Вес q⁸','Порог 0,90','Порог 0,85'],[val(m,ds=k) for m in ['shared','power8','gate90','gate85']],[muted,blue,sky,teal],4)
end('04-transfer','Степень 8 и порог 0,90 выбраны в первом сравнении на M3ED. Порог 0,85 добавлен после уточнения сетки. Новых тестовых маршрутов нет.')

page(5,'Границы применимости','Один порог меняет разную долю наблюдений',
     'Для порога 0,85 сравниваем видимые наблюдения в последнем кадре при положительном весе группы движения.')
txt(.055,.74,'Доля наблюдений с нулевым весом, %',14,navy,True)
bars([.19,.338,.329,.36],list(names.values()),[100*val('gate85','below_half',ds) for ds in names],[teal]+5*[blue],2)
txt(.055,.275,'На летнем FoMo APE выросла примерно на 10%,\nхотя порог выключил лишь 0,6% наблюдений.\nЧисло точек само по себе плохо отражает их\nвлияние на оценку движения.',11.6)
block(.543,.743,'Скорость на RTX 5060 Ti','С порогом 0,85 — от 9,65 до 11,37 кадра/с.\nНа Park получаем 10,19 при входе 10,00.\nУ порога 0,90 на Park уже 9,73 кадра/с.')
block(.543,.51,'Перенос шага на Park','Если брать ориентацию конца шага, APE\nу порога 0,85 снижается с 0,316 до 0,295 м.\nЭто пересчёт по сохранённым выходам.')
block(.543,.29,'Следующая гипотеза','Перед обнулением веса оценить, насколько\nустойчиво оставшиеся точки определяют\nперенос. Если есть слабое направление,\nсохранить мягкий вес.')
end('05-application','Измерена средняя скорость полного конвейера на подготовленных записях. У M3ED взят каждый третий кадр. Полевой режим не проверялся.')
pdf.close()
