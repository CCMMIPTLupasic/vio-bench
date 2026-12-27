import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np,csv
from pathlib import Path
N='#142D42'; G='#007565';O='#B44C23';S='#50677B';B='#3862AA';L='#DFE8ED';P='#8b5393'
mpl.rcParams.update({'font.size':9,'text.color':N,'axes.labelcolor':S,'xtick.color':S,'ytick.color':S,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':L,'grid.linewidth':.6,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlecolor':N})
def read(n):
    with open(n+'.csv')as f:return list(csv.DictReader(f))
def arr(rows,k):return np.array([float(row[k])for row in rows])
def fmt(v,k=2):return f'{v:.{k}f}'.replace('.',',').replace('-','−')
def tx(x,y,s,c=N,size=11,b=False,**kw):
    return f.text(x,y,s,color=c,fontsize=size,weight='bold' if b else 'normal',va='top',linespacing=1.44,**kw)
def ax(*a):return f.add_axes(a)
from local import names
def start(i,title,subtitle):
    global f
    f=plt.figure(figsize=(12,7.1))
    tx(.06,.954,'TWIG    /    OBSERVER                                    СОСЕДНИЕ ТРЕКИ      •      23.12.2026',G,10,True)
    tx(.94,.954,f'{i} / 4',S,10,True,ha='right')
    tx(.06,.876,title,N,19,True)
    tx(.06,.8,subtitle,S,11)
from comparisons import results
def finish(a,b):
    f.add_artist(plt.Line2D([.06,.94],[.195,.195],color=L,transform=f.transFigure))
    tx(.06,.167,a,N,10.4,True);tx(.06,.103,b,S,9.5)
    pdf.savefig(f)
    plt.close(f)
def bars(a,v,labels,low,hi,digits=2):
    a.barh(np.arange(len(v)),v,height=.56,color=[G if x>0 else O for x in v])
    for i,x in enumerate(v):a.text(x+(.018 if x>=0 else -.018)*(hi-low),i,fmt(x,digits),ha='left' if x>=0 else 'right',va='center',weight='bold',size=9)
    a.set_yticks(range(len(labels)),labels);a.invert_yaxis();a.set_xlim(low,hi)
    a.axvline(0,color=S,lw=.8);a.grid(axis='y',visible=False)
    a.set_xlabel('Снижение APE, %   →',labelpad=7)
with PdfPages('TWIG-structure.pdf')as pdf:
    start(1,'Две роли для треков в окне из трёх поз',
        'Сравнение вариантов одного модуля TWIG Balanced Observer на Tree Tunnel. Во всех запусках оценены одни и те же 993 позы.')
    tx(.06,.703,'Основные точки',G,14,True)
    tx(.06,.647,'Измеряем глубину в начале и конце шага.\nОбщая ошибка исходной глубины связывает\nневязки положения точки и диспаратности.',N,11.2)
    tx(.06,.477,'Дополнительные точки',B,14,True)
    tx(.06,.423,'Оставляем только промах поперёк\nэпиполярной линии. Он уточняет поворот.\nГлубину этих точек исключаем из уравнений.',N,11.2)
    tx(.06,.269,'Обе группы участвуют в оценке поворота,\nсмещения гироскопа и масштаба двух шагов.',S,9.5)
    a=ax(.663,.305,.262,.376)
    data=[r for r in read('observer/transfer')if r['route']=='m3ed']+read('observer/probe')
    vals={r['model']:float(r['ape']) for r in data}
    keys=['neighbor','paired','paired_neighbor','paired_all']
    bars(a,[100*(1-vals[k]/vals['base']) for k in keys],['Только соседи','Только вторая глубина','Оба фактора, до 60 px','Оба, без ограничения радиуса'],-4.5,6.8)
    finish('Лучшая APE на Tree Tunnel составила 1,226 м против 1,286 м у базы. Радиус 60 пикселей дал 1,238 м.',
           'Повторно рассчитан этап после сохранённого графа SuperPoint и CoTracker3. Короткие KLT-соответствия получены на углах Shi–Tomasi.\nСравнение с двумя глубинами и этим входным графом доступно только на одной записи. Положительные значения означают улучшение.')
    start(2,'На коротких отрезках дополнительные точки искажают масштаб',
          '34 фрагмента M3ED по 9,96 с. Сравнение с графом, где уже есть поперечная поправка по соседям и повторная глубина.')
    tx(.06,.70,'Автомобиль   /   24 фрагмента',N,13,True)
    tx(.538,.70,'Spot   /   10 фрагментов',N,13,True)
    methods=['dense','late','resample','direction','free']
    for group,left in [('car',.216),('spot',.686)]:
        vals={r['method']:float(r['gain']) for r in read('comp_summary')if r['group']==group}
        bars(ax(left,.29,.237,.36),[vals[k]for k in methods],['Все соседи с глубиной','Поздняя глубина','Сдвиг при чтении карты','Только направление','Включая треки без глубины'],*(-(26 if group=='car' else 11),5))
    finish('Ограничения по направлению на автомобиле снизили APE на 0,46 %. После подгонки масштаба выигрыш составил 6,10 %.',
          'В этом графе поворот задан гироскопом. Добавочные треки ограничивают направление переноса. На 25 отрезках восстановлены все 84 позы.\nПоказаны медианы парных процентов. Вариант с поздней глубиной подключает трек при появлении первого замера после исходного кадра.')
    start(3,'Проверка переноса на длинные записи',
          'Слева меняется только угловой фактор в Observer. Справа обе группы измерений проверены вместе с инициализацией по KLT.')
    tx(.06,.70,'Сохранённый граф CoTracker3',N,13,True)
    tx(.536,.70,'Инициализация KLT   /   M3ED',N,13,True)
    rows=results()
    bars(ax(.16,.29,.287,.36),[r['gain_vs_base']for r in rows],['Tree Tunnel','FoMo Summer','FoMo Winter','Rosario','ROVER Garden','ROVER Park'],-4.3,6.3)
    d=read('observer/klt')
    v={(r['route'],r['model']):float(r['ape']) for r in d}
    bars(ax(.64,.29,.287,.36),[100*(1-v[n,'paired_neighbor']/v[n,'base'])for n in names],list(names.values()),-11.6,3.8)
    finish('Для версии с инициализацией по KLT обе добавки вместе ухудшили APE на всех четырёх автомобильных записях.',
          'Только угловой фактор в этой версии помог на 5 из 6 записей с медианным снижением APE на 0,65 %. В обоих графиках радиус равен 60 пикселям.\nКаждый процент рассчитан относительно базы своей ветки. Зелёный цвет означает снижение ошибки, оранжевый — рост.')
    start(4,'При равном числе треков близость к опорным точкам полезна',
          'В каждой паре кадров сохраняем число дополнительных ограничений и направление трекинга. На запись приходится три выборки.')
    tx(.06,.698,'Соседи против случайной выборки',N,13,True)
    bars(ax(.176,.286,.315,.35),[r['gain_vs_random']for r in rows],['Tree Tunnel','FoMo Summer','FoMo Winter','Rosario','ROVER Garden','ROVER Park'],-1.7,6.8)
    tx(.565,.615,'5 из 6',G,26,True)
    tx(.565,.52,'На пяти записях локальный отбор лучше\nкаждой из трёх случайных выборок.\nНа Park разница меньше 0,1 %.',N,10.8)
    tx(.565,.357,'Но на обеих записях FoMo и Tree Tunnel\nисходный Observer точнее обоих вариантов\nс дополнительными угловыми ограничениями.',S,10.1)
    finish('При сохранении общей силы угловых ограничений APE улучшилась лишь на двух записях из шести.',
           'Отсчёт на графике от медианной APE трёх случайных выборок. В этом сравнении не добавляли второе измерение глубины.\nПроверка локальности проведена после первого сопоставления методов на этих же данных.')
