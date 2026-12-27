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
pdf=PdfPages('TWIG-joint.pdf')
ns=['m3ed','summer','winter','rosario']
labs=['M3ED · Tree Tunnel','FoMo · лето','FoMo · зима','Rosario 03']
data={(r['route'],r['config'],r['model']):r for r in read('results')}
def val(n,m,k='ape'):return float(data[n,'repo',m][k])
start('СОВМЕСТНАЯ ОПТИМИЗАЦИЯ','Где помогает свободная поправка глубины',
      'В одной задаче на трёх кадрах уточняем поворот, длину шага, смещение гироскопа\nи два параметра стерео. Ошибка траектории уменьшилась только на зимней записи FoMo.')
tx(.062,.796,'Среднеквадратичная ошибка положения, м',N,13,True)
tx(.062,.756,'■  TWIG',S,10,True);tx(.275,.756,'■  Совместная оценка',O,10,True);tx(.655,.756,'■  Ослабленная поправка',G,10,True)
for j,n in enumerate(ns):
    a=ax(.071+.46*(j%2),.57-.184*(j//2),.382,.115)
    values=[val(n,m)for m in ('base','joint','shrink')]
    a.set_title(labs[j],fontsize=10,pad=5)
    a.set(xlim=(0,max(values)*1.32),ylim=(2.6,-.6),yticks=[],xticks=[])
    a.barh(range(3),values,color=[S,O,G],height=.62)
    for k,v in enumerate(values):a.text(v+.025*max(values),k,fmt(v,4),va='center',color=N,fontsize=9)
tx(.062,.36,'У каждого фрагмента своя шкала. Совмещение с эталоном сохраняет масштаб. Повтор на CPU\nиспользует сохранённые результаты SuperPoint, CoTracker3 и графа. Время публикации поз совпадает.',S,9.7)
note(.285,'Что именно меняли',
     'В совместной модели диспаратность каждой точки получает поправку b + s x. Величина b общая,\nа s задаёт изменение по ширине кадра. Обе оценки и их ковариация переходят в следующую\nтройку. Модель может объяснить одну и ту же ошибку изменением глубины или длины шага.')
note(.164,'Ослабление сохранило точность, но дало мало выигрыша',
     'Если оценки на краях одного знака, берём меньшую по модулю и ослабляем её с учётом\nдисперсии. В остальных случаях поправка нулевая. Геометрическое среднее отношений APE\nснизилось всего на 0,36%. Этого мало для смены основной конфигурации.')
finish()
rows=read('selection_summary')
def group(n,m):
    return [float(r['last_b'])for r in rows if r['route']==n and r['control']=='selection' and r['support'].startswith(m)]
start('ПОЧЕМУ МЕНЯЕТСЯ МАСШТАБ','Отбор треков меняет оценку сдвига',
      'Зафиксировали траекторию и набор троек кадров. Меняли только треки, по которым\nоценивали параметры стерео. Ни одна из этих оценок не участвовала в изменении поз.')
tx(.062,.79,'Оценка общего сдвига b в конце Rosario 03, пикс.',N,13,True)
a=ax(.365,.545,.56,.206)
a.grid(axis='y',visible=False)
labels=['Все короткие треки','Случайная выборка¹','Геометрическая проверка²','Смещение свыше 10 пикс.','Штатный отбор TWIG']
a.set(xlim=(-1.7,.02),ylim=(4.5,-.5),yticks=range(5),yticklabels=labels,xticks=[-1.5,-1,-.5,0])
a.axvline(0,color=S,lw=1)
for k,key in enumerate(['all','random','angle','px','selected']):
    v=np.median(group('rosario',key))
    a.barh(k,v,height=.56,color=[S,G,B,O,O][k])
    a.text(v-.03,k,fmt(v,3),va='center',ha='right',weight='bold',fontsize=9)
lo,hi=min(group('rosario','random')),max(group('rosario','random'))
tx(.062,.498,f'¹ Медиана пяти повторов. Разброс от {fmt(lo,3)} до {fmt(hi,3)} пикс. В каждой тройке случайно брали столько же\n   соответствий, сколько оставил TWIG. ² Ограничили ошибку поперёк движения и отношение масштабов.',S,9.45)
note(.42,'Как это связано с ошибкой движения',
     'Штатный отбор предпочитает точки с большим смещением между кадрами. На Rosario он даёт\nсущественно другую оценку b. В совместном решателе ошибка вдоль пути на интервалах 10 с\nвыросла с 0,13 до 0,76 м. Поперечная осталась около 0,10 м.')
note(.295,'Где заканчивается этот вывод',
     'Истинный сдвиг камеры неизвестен. Даже при использовании всех треков для совместной\nоптимизации ошибка на Rosario составила 0,54 м при штатных 0,18 м. Отбор точек объясняет\nчасть расхождения. Простая отмена отбора проблему не решает.')
tx(.062,.17,'Примеры ограничений в других системах',N,12,True)
for y,t,u in [(.136,'VINS-Fusion  •  Условие начала уточнения положения камеры относительно IMU','https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/vins_estimator/src/estimator/estimator.cpp#L963-L984'),(.108,'Rehder и соавт.  •  Штраф за изменение стереокалибровки и порог отбраковки','https://www.mrt.kit.edu/z/publ/download/2017/rehder_iv17.pdf#page=3'),(.08,'ORB-SLAM3  •  Проверка ошибок проекции по χ²','https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/src/Optimizer.cc#L909-L915')]:
    tx(.062,y,t,B,9.45,url=u)
finish()
pdf.close()
