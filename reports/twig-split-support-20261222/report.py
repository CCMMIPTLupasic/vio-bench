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
def start(cat,title,subtitle):
    global f,i
    i+=1;f=plt.figure(figsize=(9.4,11.8))
    tx(.062,.959,'TWIG-VIO    /    '+cat,G,10,True)
    tx(.94,.959,'22 ДЕК 2026     •     '+str(i).zfill(2),S,9,True,ha='right')
    tx(.06,.918,title,N,20,True);tx(.062,.872,subtitle,S,11)
    f.add_artist(mpl.lines.Line2D([.062,.94],[.057,.057],transform=f.transFigure,c=L,lw=.8))
    tx(.062,.044,'Статичные сцены за городом     /     TWIG Balanced Observer',S,8.5)
    tx(.94,.044,'TWIG   ·   '+str(i).zfill(2),S,8.5,True,ha='right')
def finish():
    f.canvas.draw()
    for t in f.texts:
        box=t.get_window_extent().transformed(f.transFigure.inverted())
        if box.x1>.967 or box.x0<.04:print('OVER',i,round(box.x1,3),t.get_text()[:88])
    pdf.savefig(f,dpi=176);plt.close(f)
def note(y,h,s):
    tx(.062,y,h,G,12,True);tx(.062,y-.033,s,N,10.6)
def metric(x,y,num,label,c=G):
    tx(x,y,num,c,20,True);tx(x,y-.04,label,S,10)
i=0
pdf=PdfPages('TWIG-support.pdf')
ns=['m3ed','summer','winter','rosario']
labs=['Tree Tunnel','FoMo · лето','FoMo · зима','Rosario 03']
D={(r['route'],r['config'],r['model']):r for r in read('results')}
def val(n,m,k='ape',cfg='repo'):return float(D[n,cfg,m][k])
start('ОТБОР ТОЧЕК','Какие треки подходят для оценки глубины',
      'Для движения оставили штатные опоры TWIG. Для оценки сдвига диспаратности меняли\nнабор коротких треков KLT. В каждом случае поправка действует со следующей тройки кадров.')
tx(.062,.796,'Ошибка положения на исходных записях, м',N,13,True)
for x,name,c in zip([.062,.232,.46,.704],['TWIG','Все треки','Без опор TWIG','Только опоры'],[S,G,B,O]):tx(x,.755,'■  '+name,c,10,True)
for j,n in enumerate(ns):
    a=ax(.071+.46*(j%2),.556-.185*(j//2),.382,.13)
    values=[val(n,m)for m in ('base','all_soft','rest_soft','used_soft')]
    a.set_title(labs[j],fontsize=10,pad=4)
    a.set(xlim=(0,max(values)*1.32),ylim=(3.6,-.6),yticks=[],xticks=[])
    a.barh(range(4),values,color=[S,G,B,O],height=.62)
    for k,v in enumerate(values):a.text(v+.025*max(values),k,fmt(v,4),va='center',color=N,fontsize=9)
tx(.062,.347,'Шкала своя для каждого фрагмента. APE RMSE после совмещения без изменения масштаба.\nДля всех вариантов повторили CPU-часть с сохранёнными результатами SuperPoint, CoTracker3 и графа.',S,9.55)
note(.275,'Опоры можно использовать повторно',
     'На Rosario коррекция по одним опорам увеличила ошибку с 0,176 до 2,805 м. Исключение опор\nтоже ухудшило результат. На всех треках получили 0,177 м. В среднем по четырём фрагментам\nполный набор снизил APE на 0,31% по геометрическому среднему отношений.')
note(.159,'Дальние и ближние точки помогают различить две ошибки',
     'Для одинаковой глубины изменение масштаба шага и общий сдвиг диспаратности могут дать\nодинаковое смещение на изображении. Разные глубины позволяют разделить эти эффекты.\nУзкий отбор по смещению точки иногда лишает оценку этой информации.')
finish()
start('КОНТРОЛЬ С ИЗВЕСТНЫМ ОТВЕТОМ','Как отбор создаёт ложную поправку',
      'В статичной синтетической сцене камера движется вбок. Истинная ошибка калибровки нулевая.\nДобавили только независимый шум трекера с отклонением 0,7 пикселя по каждой координате.')
r=[q for q in read('synthetic') if float(q['flow_sd'])==.7 and float(q['stereo_sd'])==0]
tx(.062,.789,'Оценка общего сдвига в 12 повторах, пикс.',N,13,True)
a=ax(.295,.582,.618,.161)
a.set(xlim=(-2.95,.5),ylim=(3.5,-.5),yticks=range(4),yticklabels=['Все 512 наблюдений','32 случайных','32 по истинному сдвигу','32 по измерению'],xticks=[-2.5,-2,-1.5,-1,-.5,0,.5])
a.grid(axis='y',visible=False);a.axvline(0,color=S,lw=1)
for k,name in enumerate(['full','random','true','large']):
    vs=np.array([float(x['b'])for x in r if x['support']==name])
    c=O if k==3 else G
    a.scatter(vs,k+np.linspace(-.19,.19,len(vs)),s=14,c=c,alpha=.7)
    a.text(min(vs)-.085,k,fmt(vs.mean(),4),ha='right',va='center',weight='bold',color=c)
tx(.062,.534,'Точки показывают отдельные повторы, числа — среднее. Истинное смещение доступно только\nв симуляции. Третья и четвёртая группы отличаются тем, какое смещение использовали при отборе.',S,9.8)
note(.46,'Что происходит у порога отбора',
     'При прочих равных у точки больше шансов попасть в выборку, если случайная ошибка трекера\nувеличила измеренное смещение. Даже симметричный шум после такого отбора может иметь\nненулевое среднее. Решатель объясняет часть расхождения ошибкой глубины.')
tx(.062,.334,'Как проверили исправление',N,12,True)
tx(.062,.296,'Объединили два измерения с весами, обратными их дисперсиям. Дополнительно уточнили глубину\nпри расчёте производных. При шуме стерео 0,5 пикселя и трекера 0,7 пикселя средняя оценка\nдля 32 точек стала почти нулевой. Затем задали известное смещение +0,5 пикселя.',N,10.15)
metric(.062,.198,'+0,500','истинный сдвиг, пикс.',S)
metric(.385,.198,'+0,006','оценка по 32 точкам',O)
metric(.71,.198,'+0,457','по всем 512 точкам',G)
tx(.062,.108,'Узкая выборка почти не реагирует на реальное изменение. Нулевой результат на чистой сцене\nсам по себе ещё не подтверждает, что модель правильно оценивает сдвиг.',S,9.7)
finish()
start('ИЗМЕНЕНИЕ ВО ВРЕМЕНИ','Что происходит при внезапном сдвиге',
      'Изменили диспаратность KLT на ±0,5 пикселя после трети, половины или двух третей записи.\nДетектору неизвестны знак, время и сам факт изменения. Входы графа остались прежними.')
tx(.062,.788,'Поправка, которую TWIG передаёт в оценку движения, пикс.',N,12.5,True)
tx(.062,.75,'━  Исходная запись',S,10,True);tx(.367,.75,'━  Внесён сдвиг −0,5 пикс.',B,10,True);tx(.72,.75,'┄  Истинный сдвиг',O,10,True)
from validate_ct import load
for j,n in enumerate(ns[:2]):
    a=ax(.111+j*.453,.531,.352,.151)
    a.set_title(labs[j],fontsize=10,pad=7)
    raw=load(n);start_time=raw['native'][0,0];duration=raw['at'][-1]-start_time
    a.set(xlim=(0,duration),ylim=(-.59,.23),xticks=[0,30,60,90],yticks=[-.5,-.25,0,.2],xlabel='Время, с')
    for cfg,c in [('repo',S),('jump-0.5',B)]:
        tr=np.load(f'ct/{n}-{cfg}-change.npz')['trace']
        a.plot(tr[:,0]-start_time,tr[:,1],lw=1.6,color=c,alpha=.95)
    a.plot([0,duration/2,duration/2,duration],[0,0,-.5,-.5],color=O,ls='--',lw=1.2)
tx(.062,.454,'До смены диспаратности обе оценки совпадают. На летнем FoMo уже на 33-й секунде появилась\nпоправка −0,39 пикселя. В этот момент в данные ещё не вносили изменений.',S,9.85)
metric(.062,.382,'20 из 24','сценариев с меньшей APE',G)
metric(.415,.382,'−42,6%','при внесённом сдвиге',G)
metric(.731,.382,'+24,0%','на исходных данных',O)
tx(.062,.303,'Сравнение с TWIG на тех же входах. Проценты отражают геометрическое среднее отношений APE.\nВсе 24 сценария получены на четырёх записях. Они не являются независимыми маршрутами.',S,9.75)
note(.227,'Автоматическую поправку оставляем выключенной',
     'На исходном летнем FoMo APE выросла с 0,216 до 0,520 м. Даже с отдельной гипотезой смены\nпрофиля ошибки по ширине кадра она составила 0,452 м. Движение и структура сцены могут\nизменить оценку сдвига без изменения калибровки. Для проверки причины нужна независимая\nглубина или одновременные измерения стереопары с известной калибровкой.')
finish()
pdf.close()
