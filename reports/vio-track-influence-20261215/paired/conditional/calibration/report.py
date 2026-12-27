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

import csv,zipfile,io,sys
from analyze_run import align,pairs
from matplotlib.ticker import FuncFormatter
def read_csv(p):
 with open(d/p) as f:return list(csv.DictReader(f))
data=read_csv('validated.csv')
lookup={(x['ds'],x['variant'][6:]):x for x in data}
names=['Tree Tunnel','Sand 1','Into Ponds Short','UCity · 120 с']
keys=['m3ed','sand','ponds','city']
def values(tag,measure='APE',ds=keys):
 return np.array([float(lookup.get((s,tag),{}).get(measure,np.nan)) for s in ds])
def grid(ax):
 ax.set_axisbelow(True);ax.grid(axis='y',color=light)
 ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:('%g'%x).replace('.',',')))
def grouped(ax,labels,sets,title,*,digits=2):
 n=len(sets);pos=np.arange(len(labels))
 top=np.nanmax(np.concatenate([v for _,_,v in sets]))
 for j,(label,c,vals) in enumerate(sets):
  offset=(j-.5*(n-1))*.74/n
  bars=ax.bar(pos+offset,vals,width=.68/n,label=label,color=c)
  for a,h in zip(pos+offset,vals):
   if np.isfinite(h):ax.text(a,h+.024*top,fmt(h,digits),color=c,weight='bold',ha='center',size=11 if n<3 else 9.5)
 ax.set_xticks(pos,labels);ax.set_ylim(0,top*1.2);grid(ax)
 ax.set_title(title,loc='left',size=13,pad=14)
 ax.legend(loc='lower right',bbox_to_anchor=(1,1.015),ncol=n,frameon=False,fontsize=10)
def read_npz(z,p):
 return np.load(io.BytesIO(z.read(p)))
def load_path(z,ds,mode):
 a=lookup[ds,mode];r=a['run']
 g=read_npz(z,f'{r}/{ds}.npz')['gt']
 live=np.loadtxt(io.BytesIO(z.read(f'{r}/{ds}-single{mode}/live.txt')))
 j,i=pairs(live[:,0],g);x=g[i,1:4];p=align(live[j,1:4],x)
 return live[j,0]-live[j[0],0],x,p

def overview():
 page(1,'Стерео  /  M3ED  /  Исходные записи','Автокоррекция улучшает три траектории из четырёх',
      'Сравниваем два способа задать глубину на этапе оценки длины шага. Остальные части TWIG одинаковы.')
 grouped(fig.add_axes([.09,.34,.84,.34]),names,[
    ('Фиксированные +1,5 пикселя',muted,values('MetricFixed')),('Оценка на ходу',teal,values('MetricSix'))],'Ошибка траектории APE, м  ↓')
 txt(.055,.242,'Городской фрагмент',15,blue,True)
 txt(.055,.196,'Параметры выбраны до проверки на UCity.\nБез поправки ошибка составила 5,41 м.',12)
 txt(.54,.242,'Tree Tunnel',15,red,True)
 txt(.54,.196,'Ручная настройка подобрана на этой записи.\nАвтооценка завысила длину пути примерно на 16 м.',12)
 end('01-ape','APE — среднеквадратичная ошибка положения после поворота и переноса без подгонки масштаба. Ниже лучше.')

def trajectories(z):
 page(2,'Проверка переноса','UCity  ·  1 000 кадров на другой калибровке',
      'Взяли отрезок от 216 до 336 с. Время на графике отсчитывается от начала сопоставленной части маршрута.')
 ax=fig.add_axes([.065,.205,.405,.48]);bx=fig.add_axes([.56,.205,.375,.48])
 for idx,(mode,label,c) in enumerate([('Raw','Без поправки',gold),('MetricFixed','+1,5 пикселя',red),('MetricSix','Автооценка',teal)]):
  t,x,y=load_path(z,'city',mode)
  if not idx:
   origin=x[0];U,S,V=np.linalg.svd(x-x.mean(0),full_matrices=False)
   def plan(x):return ((x-origin)@V[:2].T).T
   ax.plot(*plan(x),lw=3.8,c=navy,alpha=.6,label='Эталон')
  ax.plot(*plan(y),lw=1.6,c=c,label=label)
  bx.plot(t,np.linalg.norm(x-y,axis=1),c=c,lw=1.7)
 for a in (ax,bx):grid(a)
 ax.set_aspect('equal',adjustable='datalim')
 ax.set_title('Проекция на плоскость пути, м',loc='left',size=13)
 bx.set_title('Ошибка положения, м',loc='left',size=13)
 bx.set_xlabel('Время, с')
 fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.50,.773),frameon=False,ncol=4)
 end('02-city','Общая плоскость главных направлений эталона. Каждая оценка совмещена с эталоном в 3D с единичным масштабом.')

def bias():
 page(3,'Проверка глубины','Какая поправка нужна по данным лидара',
      'Точки показывают медиану разности fB / Z и измеренного диспаритета. Лидар используется только для проверки.')
 for j,(ds,label) in enumerate(zip(keys,names)):
  ax=fig.add_axes([.084+.458*(j%2),.49-.31*(j//2),.385,.198])
  m=np.load(d/(ds+'-trace.npz'))['Six']
  ax.scatter(m[:,0]*.12,m[:,1],s=7,color=blue,alpha=.46,label='Лидар')
  ax.axhline(1.5,color=red,lw=1.2,ls='--',label='Фиксированная')
  run=lookup[ds,'MetricSix']['run']
  tr=np.loadtxt(io.BytesIO(z.read(f'{run}/{ds}-singleMetricSix/offset.txt')))
  ax.plot(tr[:,0]*.12,tr[:,1],color=teal,lw=1.75,label='Автооценка')
  ax.set_ylim(-.3,2.4);grid(ax)
  ax.set_title(label+'   /   '+str(len(m))+' кадров',loc='left',size=12)
  if j%2==0:ax.set_ylabel('Поправка, пикс.')
  if j>1:ax.set_xlabel('Время, с')
 fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.94,.786),frameon=False,ncol=3,fontsize=10)
 end('03-depth','Не менее 10 пригодных точек на кадр. Для UCity покрытие разрежено. Учитываются движение, дисторсия и взаимная поза датчиков.')

def mechanism():
 page(4,'Метод','Одна поправка для точек на разной глубине',
      'Движение оцениваем по соседним кадрам. Поворот получаем из гироскопа, а перенос и сдвиг глубины ищем вместе.')
 txt(.058,.72,'1    Измерение стереопары',16,blue,True)
 txt(.058,.644,r'$Z_i = fB\,/\,(d_i + b)$',21)
 txt(.058,.553,'d — разница горизонтальных координат точки.\nb — общая поправка в пикселях.\nf — фокусное расстояние в пикселях.\nB — расстояние между камерами в метрах.',12)
 txt(.058,.347,'2    Что ограничивает поправку',16,blue,True)
 txt(.058,.283,'При одинаковой глубине всех точек изменение b\nможно объяснить другим переносом. Пропускаем\nпары без разброса глубин и заметного движения.',12)
 txt(.545,.72,'3    Как связаны трек и движение',16,teal,True)
 txt(.545,.644,r'$y_i \sim R x_i + (d_i+b)\,t/(fB)$',19)
 txt(.545,.553,'x и y — лучи одной точки в двух кадрах.\nR — поворот, t — перенос в координатах камеры.\nПодбираем перенос и b по всем трекам пары.\nБольшие ошибки получают меньший вес.',12)
 txt(.545,.347,'4    Как обновляем глубину',16,teal,True)
 txt(.545,.283,'Берём медиану по доступным наборам треков\nв тройке кадров, затем по последним 10 секундам.\nНачинаем с нуля. Нужны четыре пригодные тройки.',12)
 end('04-model','Используются имеющиеся локальные треки Лукаса — Канаде. Основная визуальная ветка SuperPoint и CoTracker3 остаётся включённой.')

def failures():
 page(5,'Стресс-тест  /  Искусственный сдвиг','Сдвиг до сопоставления может сорвать оценку пути',
      'Одинаковый сдвиг −1 пиксель внесён в два разных места. В обоих случаях метод оценивает поправку самостоятельно.')
 ds=keys
 grouped(fig.add_axes([.086,.329,.84,.37]),names,[('После отбора глубин',teal,values('AddN1',ds=ds)),
    ('До стереосопоставления',red,values('MetricN1',ds=ds))],'APE, м  ↓')
 txt(.055,.235,'Количество доступных соответствий меняется',15,red,True)
 txt(.055,.184,'На Tree Tunnel медиана падает с 395 до 303, на Sand с 269 до 192 на тройку кадров. Меняются также состав\nточек и сами соответствия. Такой опыт не позволяет приписать всю потерю точности одному порогу.',11.5)
 end('05-loss','Сдвиг изображения имитирует одну составляющую ошибки стереогеометрии. Полная устойчивость к ошибкам калибровки не доказана.')

def rgb():
 page(6,'RGB-D  /  M3DGR','Разброс глубины растёт с расстоянием',
     'По Grass02 оценили зависимость разброса от расстояния. Проверили её на Grass01 и Z-Rough-Road01.')
 a=fig.add_axes([.095,.32,.355,.37])
 zz=np.linspace(.8,8.5,120)
 a.plot(zz,(.03+.02*zz)*100,c=muted,lw=2,label='Прежняя модель')
 a.plot(zz,np.hypot(.00617807,.00329739*zz**2)*100,c=teal,lw=2,label='Квадратичная')
 a.set_xlabel('Расстояние, м');a.set_ylabel('Разброс, см');grid(a)
 a.set_title('Модель для одного кадра',loc='left',size=13)
 a.legend(frameon=False,fontsize=10,loc='upper left')
 data=read_csv('depth_uncertainty.csv')
 b=fig.add_axes([.55,.32,.38,.37])
 for j,(key,label,c) in enumerate([('legacy','Прежняя',muted),('quadratic','Квадратичная',teal)]):
  vals=[float(r['coverage_1'])*100 for r in data if r['model']==key and r['lag']=='1' and r['ds']!='grass2']
  pos=np.arange(2)+.32*(j-.5);b.bar(pos,vals,.28,color=c)
  for x,y in zip(pos,vals):b.text(x,y+2,fmt(y,1)+'%',ha='center',weight='bold',color=c)
 b.set_ylim(0,106);b.set_xticks([0,1],['Grass01','Z-Rough-Road01']);grid(b)
 b.axhline(68.27,ls='--',color=gold,lw=1.5)
 b.set_title('Доля ошибок в пределах одной σ, %',loc='left',size=13)
 txt(.055,.218,'Ориентир для нормальной ошибки — 68,3%. Временная невязка включает ошибки движения, регистрации и трекинга.\nОна показывает согласованность измерений. Для оценки выигрыша в одометрии отдельно считаем APE.',12)
 end('06-rgbd','Зарегистрированная глубина RealSense D435i. Интервал около 0,1 с. Оценка движения и проверка выполнены на разных точках.')

def controls():
 page(7,'Стерео  /  Абляция','Где поправка влияет на траекторию',
      'В трёх вариантах задаём одни и те же +1,5 пикселя. Меняем только этап, на котором поправка действует.')
 grouped(fig.add_axes([.09,.34,.84,.34]),names[:3],[
    ('Граф поз',muted,values('BA')[:3]),('Оба этапа',blue,values('FixedZero')[:3]),
    ('Длина шага',teal,values('Packet')[:3])],'APE, м  ↓')
 txt(.055,.242,'Поправка в графе не заменяет поправку длины шага',15,blue,True)
 txt(.055,.19,'Когда граф сам оценивал сдвиг и передавал его на оба этапа, APE достигла 87,95 м на Tree Tunnel,\n153,04 м на Sand и 33,58 м на Ponds. Этот вариант исключили из основной проверки.',12)
 end('07-controls','Здесь поправку применяем до сборки пакета треков. На с. 1 фиксированный контроль и автокоррекция применяются к уже собранному пакету.')

def reference():
 page(8,'Стерео  /  Исходные записи','Что даёт оценка взаимной позы камер',
      'В обоих вариантах TWIG использует те же треки. Меняется способ пересчитать глубину перед оценкой длины шага.')
 grouped(fig.add_axes([.09,.345,.84,.335]),names[:3],[
    ('С геометрией TESO',blue,values('TESO')[:3]),('С поправкой TWIG',teal,values('MetricSix')[:3])],'APE, м  ↓')
 txt(.055,.252,'Как встроили TESO',14,blue,True)
 txt(.055,.205,'Взяли авторский оптимизатор и SIFT. Для каждой\nточки пересчитали глубину по взаимной позе камер.\nПоиск пяти соседей выполнили точным перебором.',11.4)
 txt(.54,.252,'Граница сравнения',14,blue,True)
 txt(.54,.205,'Повторное выравнивание снимков не выполняли.\nРасчёт TESO занял ещё 107–109 мс на пару на CPU.\nЗдесь сравниваются две интеграции в TWIG.',11.4)
 end('08-teso','Moravec, Šára, Sugimoto. TESO, 2026. Внешняя оценка рассчитана по ходу видео и воспроизведена по меткам кадров. arxiv.org/abs/2604.19420.')

rg=['grass2','grass1','rough']
rnames=['Grass02','Grass01','Z-Rough-Road01']
def rv(mode,measure='APE'):return values(mode,measure,rg)

def rgb_ape():
 page(9,'RGB-D  /  M3DGR','Какая поправка нужна готовой карте глубины',
      'Сравниваем две поправки по движению с исходной картой глубины. Все три маршрута сняты на D435i.')
 grouped(fig.add_axes([.09,.35,.84,.33]),rnames,[
    ('Исходная',muted,rv('Raw')),('К глубине Z',red,rv('Z')),('К обратной глубине 1/Z',teal,rv('Inv'))],'APE, м  ↓')
 txt(.055,.252,'Веса по разбросу',14,blue,True)
 txt(.055,.205,'Если обновлять только веса длины шага в движении,\nизменение APE на всех трёх маршрутах меньше 1,4 см.\nДостоверного улучшения не видно.',11.2)
 txt(.54,.252,'Одна модель на все этапы',14,blue,True)
 txt(.54,.205,'С фиксированной моделью разброса со с. 6 в графе\nи в оценке шага получили 0,95 м, 3,26 м и 1,84 м.\nНа двух записях точность снизилась.',11.2)
 end('09-rgb-ape','Для поправок к Z и 1/Z используем окно 30 с и минимум 8 пригодных троек. Зависимость разброса от расстояния оценена на Grass02.')

def rgb_check():
 page(10,'RGB-D  /  Контроль без эталона','Точнее предсказать точку ещё не значит точнее ехать',
      'На половине точек оцениваем движение, на остальных проверяем прогноз через 0,4 с. Затем меняем роли.')
 source=read_csv('rgbd_validation.csv')
 def v(mode):return np.array([float(next(r['mean_loss'] for r in source if r['ds']==s and r['lag']=='4' and r['method']==mode)) for s in rg])
 for j,(title,y) in enumerate([('Изменение ошибки проекции, %',100*(v('Z')/v('Raw')-1)),('Изменение APE, %',100*(rv('Z')/rv('Raw')-1))]):
  ax=fig.add_axes([.095+.455*j,.365,.373,.30])
  ax.barh([2,1,0],y,color=red if j else teal,height=.55)
  ax.set_yticks([2,1,0],['Grass02','Grass01','Rough'])
  ax.axvline(0,color=navy,lw=1)
  ax.set_xlim((0,100) if j else (-1.05,0))
  ax.set_title(title,loc='left',size=13,pad=14)
  for k,y0 in enumerate(y):
   ax.text(y0+(2 if j else -.03),2-k,('+' if j else '')+fmt(y0,1 if j else 2)+'%',ha='left' if j else 'right',va='center',color=red if j else teal,weight='bold')
 txt(.055,.255,'Почему важна независимая проверка расстояния',14,blue,True)
 txt(.055,.205,'В обоих графиках добавляем оценённую поправку к Z. Если все глубины и перемещения увеличить в одно и то же\nчисло раз, проекция не изменится. Для проверки масштаба на Scout нужна известная дистанция или внешний эталон.',11.8)
 end('10-projection','Слева средняя log(1 + e²) по парам кадров, e — двусторонняя ошибка в пикселях. Для проверки берём поправку, полученную до пары.')

def rgb_shift():
 page(11,'RGB-D  /  Известное искажение','Как отличить реакцию на сдвиг от абсолютной точности',
      'Добавили или вычли 10 см у допустимых глубин. Сравниваем с той же записью без искажения на тех же метках времени.')
 rows=read_csv('rgb_recovery.csv')
 def measured(step,key):
  return np.array([float(next(row[key] for row in rows if row['ds']==ds and row['model']=='Z' and float(row['step'])==step))*100 for ds in rg])
 for j,tag in enumerate(['P','N']):
  ax=fig.add_axes([.09+.454*j,.362,.39,.286])
  grouped(ax,['Grass02','Grass01','Rough'],[('Без коррекции',muted,rv('RawZ'+tag)),('Авто',teal,rv('AutoZ'+tag))],(' +10' if not j else ' −10')+' см  ·  APE, м')
  ax.get_legend().remove()
 fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.94,.766),frameon=False,ncol=2)
 txt(.055,.257,'На исходных данных сама поправка уже положительна',14,blue,True)
 txt(.055,.205,'Медианы по маршрутам составили '+',  '.join(fmt(v,1) for v in measured(.1,'median_clean'))+' см. При добавлении 10 см поправка изменилась на '+',  '.join(fmt(v,2) for v in measured(.1,'delta_med'))+' см.\nДаже при точной реакции на изменение абсолютное смещение датчика остаётся неизвестным.',11.6)
 end('11-z-shift','Разность оценок взята на парах с 8 и более голосами в обоих окнах. Без точной опоры нельзя отождествлять начальную поправку с ошибкой датчика.')

def tree():
 page(12,'Tree Tunnel  /  Исходная запись и стресс-тесты','На исходной записи точнее фиксированная поправка',
     'Меняем только правое изображение. В обоих методах поправка действует на этапе оценки длины шага.')
 def get(tags):return np.array([values(s)[0] for s in tags])
 grouped(fig.add_axes([.09,.345,.84,.334]),['Исходное видео','Искусственная волна','Искусственный скачок'],[
    ('Фиксированные +1,5 пикселя',muted,get(['MetricFixed','FixedWave','FixedJump'])),
    ('Автооценка',teal,get(['MetricSix','AutoWave','AutoJump']))],'Tree Tunnel  ·  APE, м  ↓')
 txt(.055,.245,'Исходный Balanced',14,blue,True)
 txt(.055,.199,'При коррекции и в графе, и при оценке шага\nAPE составляет 2,09 м. На графике обе поправки\nприменены только при оценке шага.',11.4)
 txt(.54,.245,'Два искусственных искажения',14,blue,True)
 txt(.54,.199,'Волна меняет сдвиг от −1 до +1 пикселя за половину\nпериода в 80 с. При скачке сдвиг меняется сразу\nс 0 до +1, затем до −1 пикселя.',11.4)
 end('12-tree','На исходной записи повторные запуски с автоматической поправкой дали 4,22 м. Сравнение на одном маршруте и одинаковых метках времени.')

def transient():
 page(13,'Стресс-тест  /  Искусственный скачок','После скачка сдвига оценка запаздывает на 6–16 с',
      'На 35-й секунде сдвигаем правый снимок на пиксель влево, на 75-й — на два пикселя вправо.')
 response=np.load(d/'response.npz')
 ax=fig.add_axes([.09,.366,.84,.30])
 for i,(ds,label,col) in enumerate(zip(keys[:3],names[:3],[teal,blue,red])):
  t,v,y,*_=response[ds+'_late_Jump'].T
  if i==0:ax.step([0,35,75,120],[0,1,-1,-1],where='post',color=navy,lw=2,ls='--',label='Внесённый сдвиг')
  ax.plot(t,y,color=col,label=label,lw=1.6)
 ax.set_xlim(0,120);ax.set_ylim(-1.6,1.6)
 ax.set_xlabel('Время, с');ax.set_ylabel('Искусственный сдвиг, пикс.');grid(ax)
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=4,frameon=False)
 txt(.055,.242,'Резкая смена',14,blue,True)
 txt(.055,.194,'На Sand оценка отстала от первого скачка на 12 с.\nAPE выросла с 22,17 м при фиксированной поправке\nдо 28,37 м при автоматической.',11.4)
 txt(.54,.242,'Плавная смена',14,blue,True)
 txt(.54,.194,'При синусоидальном сдвиге с периодом 80 с APE\nснизилась на всех трёх маршрутах. На Ponds\nошибка уменьшилась с 9,03 до 4,60 м.',11.4)
 end('13-response','Из поправки на исходной записи вычтена поправка на изменённой. Задержка до первых трёх последовательных попаданий в допуск ±0,2 пикселя.')

def limits():
 page(14,'Стресс-тест  /  Искусственное искажение','Поворот камер и масштаб требуют разных поправок',
      'В каждом опыте вносим одно искажение. Левая камера, трекер, гироскоп и траектория для оценки остаются теми же.')
 for j,(mode,title) in enumerate([('Vertical','Сдвиг по вертикали на 2 пикселя'),('Yaw','Поворот правой камеры на 0,002 рад')]):
  ax=fig.add_axes([.09+.454*j,.362,.39,.286])
  grouped(ax,['Tree Tunnel','Sand','Ponds'],[('Фиксированная',muted,values('Fixed'+mode)[:3]),('Автооценка',teal,values('Auto'+mode)[:3])],title,digits=1)
  ax.get_legend().remove()
 fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.94,.769),frameon=False,ncol=2)
 txt(.055,.746,'APE, м  ↓',13,blue,True)
 txt(.055,.257,'Общая ошибка масштаба',14,blue,True)
 txt(.055,.202,'Умножили все глубины на 1,1. На Tree Tunnel автоматическая поправка дала APE 30,27 м, на Grass02 — 2,40 м.\nДля сравнения, на исходных данных с теми же поправками получили 4,22 м и 1,13 м соответственно.',11.7)
 end('14-limit','Для синтетического поворота использована гомография правой камеры. Столбцы показывают один знак поворота. Второй знак есть в исходных данных.')

def resources():
 page(15,'Протокол','Что измерили и как проверили результаты',
      'RTX 5060 Ti. Время включает SuperPoint и CoTracker3, на M3ED также вычисление стереоглубины.')
 ax=fig.add_axes([.09,.411,.84,.24])
 x=np.r_[values('MetricSix','stream_hz'),rv('Raw','stream_hz')]
 y=np.r_[values('MetricSix','fps'),rv('Raw','fps')]
 grouped(ax,['Tree Tunnel','Sand','Ponds','UCity','Grass02','Grass01','Rough'],[('Поток кадров',muted,x),('Обработка',teal,y)],'Кадры в секунду',digits=1)
 txt(.055,.309,'Ограничение по задержке',14,blue,True)
 txt(.055,.257,'На M3ED обработка опережает входной поток,\n95-й процентиль времени расчёта достигает 261 мс.\nВ Tree Tunnel опубликовано 993 из 1 027 поз.\nНа остальных маршрутах есть все выходные позы.',11.3)
 txt(.54,.309,'Проверка точности',14,blue,True)
 txt(.54,.257,'На M3ED сопоставили все позы, кроме одной на Ponds.\nНа RGB-D эталон доступен примерно для половины\nкадров. Для вариантов одного маршрута сверены\nодинаковые временные метки.',11.3)
 end('15-protocol','Обычная автопоправка на M3ED, исходная глубина на M3DGR. Записи подаются без пауз. Сравнение частот не гарантирует выдачу каждой позы в срок.')

def support():
 page(16,'Стресс-тест  /  Искусственный сдвиг','Что меняет поправка до отбора глубин',
      'Правый снимок сдвинут на пиксель вправо. Для раннего отбора точек используем предыдущую оценку.')
 grouped(fig.add_axes([.09,.34,.84,.34]),names,[
    ('После отбора',muted,values('MetricN1')),('До отбора',teal,values('FeedN1'))],'APE при сдвиге −1 пиксель, м  ↓')
 txt(.055,.244,'Цена на исходных записях',14,blue,True)
 txt(.055,.191,'Без искажения ранняя коррекция дала APE '+',  '.join(fmt(v,2) for v in values('FeedSix'))+' м в порядке маршрутов на графике.\nДля сравнения, при коррекции после отбора получили 4,22,  4,59,  2,87 и 0,82 м.',11.9)
 end('16-support','Ранняя поправка влияет также на начальную глубину графа. Перед оценкой нового сдвига старую поправку вычитаем. Время её получения проверено.')

def horizontal():
 page(17 if ("city","FeedSix") in lookup else 16,'Стерео  /  Структура ошибки','Разным частям кадра нужна разная поправка',
     'На одной высоте и сходной глубине справа требуется примерно на 0,2 пикселя больше поправки, чем слева.')
 t=read_csv('tilt.csv')
 def v(mode):return np.array([float(r['medrel']) for r in t if r['model']==mode])
 grouped(fig.add_axes([.09,.39,.84,.285]),names[:3],[
    ('Общая поправка',muted,v('scalar')),('С учётом координаты',teal,v('tilt'))],'Относительная ошибка глубины, %  ↓')
 txt(.055,.293,r'$Z = fB\,/\,\left[d + b + s\,(u-319{,}5)/320\right]$',17,blue,True)
 txt(.055,.218,'u — горизонтальная координата точки на снимке шириной 640 пикселей. По движению оцениваем общую\nпоправку b и наклон s. В этой проверке берём один набор треков на пару кадров. Лидар нужен только для оценки.\nВ UCity для сравнения левой и правой частей при одинаковых условиях подошли лишь семь кадров.',11.6)
 end('17-tilt','Отдельная CPU-проверка на сохранённых треках. Для сравнения сторон фиксируем кадр, полосу высотой 80 пикселей и интервал диспаритета 0,5 пикселя.')

def horizontal_ape():
 page(18,'Стерео  /  Исходные записи','Как пространственная поправка влияет на путь',
      'В обоих вариантах оставляем полный трекер и исправляем только глубину треков при оценке длины шага.')
 grouped(fig.add_axes([.09,.34,.84,.34]),names,[
    ('Общая поправка',muted,values('MetricSix')),('С учётом координаты',teal,values('Field'))],'APE, м  ↓')
 txt(.055,.242,'Один набор параметров',14,blue,True)
 txt(.055,.19,'Общий сдвиг оцениваем по последним 10 с, наклон по 30 с. Если используемые точки расположены близко\nдруг к другу по горизонтали, наклон по такой паре не обновляем. Новую гипотезу проверили после анализа\nвсех четырёх маршрутов. Для независимого подтверждения нужен следующий маршрут.',11.5)
 end('18-field','По одному дополнительному запуску на маршрут. Порядок экспериментов важен для интерпретации. Только модель с одним сдвигом выбрана до UCity.')

def studies():
 page(19 if ("city","Field") in lookup else 17,'Источники','Как эта задача решается в других работах',
    'Ссылки на публикации, код и документацию открываются по нажатию на заголовок.')
 for i,(title,url,detail) in enumerate([
  ('Stereo VIO with Online Baseline Calibration  ·  ICRA 2020','https://doi.org/10.1109/ICRA40945.2020.9197581','Параметры стереопары входят в оценку состояния вместе с движением камеры и IMU.'),
  ('TESO  ·  Moravec, Šára и Sugimoto','https://arxiv.org/abs/2604.19420','Взаимную позу камер отслеживают по соответствиям левого и правого изображения.'),
  ('BAD SLAM  ·  Schöps, Sattler и Pollefeys','https://github.com/ETH3D/badslam/blob/master/applications/badslam/doc/command_line.md','В RGB-D SLAM можно одновременно уточнять траекторию, карту и параметры глубины.'),
  ('RealSense D400  ·  самокалибровка и Tare','https://dev.realsenseai.com/docs/intel-realsense-self-calibration-for-d400-series-depth-cameras/','Для исправления абсолютной дальности устройство использует известную дистанцию до цели.'),
  ('M3ED  ·  формирование глубины','https://github.com/daniilidis-group/m3ed/blob/main/build_system/lidar_depth/fasterlio_gt.py#L56-L84','При переносе глубины в обычную камеру учитываем движение, оптические оси и дисторсию.'),
  ('M3DGR  ·  записи наземного робота','https://github.com/sjtuyinjie/M3DGR','Проверяем зарегистрированную карту глубины RealSense D435i на Grass01, Grass02 и Z-Rough-Road01.')]):
  y=.74-.106*i
  txt(.055,y,title,13.4,blue,True).set_url(url)
  txt(.055,y-.042,detail,11.6)
 end('19-sources','Идентификаторы задач, исходные траектории и код проверки собраны в архиве. Список литературы с пояснениями находится в references.md.')

if __name__=='__main__':
 with zipfile.ZipFile(sys.argv[1]) as z, PdfPages(sys.argv[2]) as pdf:
  overview();trajectories(z);bias();mechanism();failures();rgb()
  controls();reference();rgb_ape();rgb_check()
  if ('rough','AutoScale') in lookup:rgb_shift()
  tree();transient();limits();resources()
  if ('city','FeedSix') in lookup:support()
  horizontal()
  if ('city','Field') in lookup:horizontal_ape()
  studies()
