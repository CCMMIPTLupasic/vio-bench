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
    tx(.062,.044,'Статичные сцены за городом     /     M3ED Tree Tunnel',S,8.5)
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
pdf=PdfPages('TWIG-revisions.pdf')
def row(name,**kw):
    return next(r for r in read(name) if all(r[k]==v for k,v in kw.items()))
def value(file,k,**kw):return float(row(file,**kw)[k])
def title(a,s):
    a.set_title(s,loc='left',size=11,weight='bold',pad=14)
    a.set_axisbelow(True);a.grid(axis='y',color=L,lw=.7)
def bars(a,vals,labels,colors,k=2):
    a.bar(np.arange(len(vals)),vals,color=colors,width=.65)
    a.set_ylim(0,max(vals)*1.21)
    a.set_xticks(np.arange(len(vals)),labels,fontsize=8.5)
    for j,v in enumerate(vals):a.text(j,v+max(vals)*.032,fmt(v,k),ha='center',color=colors[j],weight='bold',size=9.5)
start('ИСТОРИЯ ТРЕКА','Когда стоит оставить первую координату','CoTracker3 несколько раз оценивает одну точку в одном и том же кадре.\nНа двух участках Tree Tunnel поздние версии чаще сокращают видимое смещение.')
metric(.062,.792,'−7,5 %','APE на участке A')
metric(.366,.792,'−6,4 %','APE на участке Б')
metric(.658,.792,'288 поз','в двух отдельных графах',B)
methods=['latest','mean','gls','first'];cols=[O,S,B,G];labels=['Последняя','Средняя','С учётом\nсвязи','Первая']
for x,key,label in [(.106,'pathA','А    /    4,20–28,56 с    ·    171,49 м'),(.574,'pathB','Б    /    28,68–38,64 с    ·    82,05 м')]:
    a=ax(x,.478,.356,.185)
    title(a,label)
    bars(a,[value('trajectory','ape',key=key,rotation='gyro',method=m) for m in methods],labels,cols)
    a.set_ylabel('APE RMSE, м')
note(.395,'Что менялось в расчёте','В каждом варианте одни и те же кадры, маски видимости, глубина исходной точки и вращение\nиз гироскопа. Меняли координату точки в целевом кадре. APE измеряет отклонение позиций\nот эталона после совмещения траекторий без изменения масштаба.')
note(.28,'Почему важна длина пути','На участке Б оценка длины пути выросла с 71,33 до 71,98 м. Обе оценки сильно занижены.\nЕсли при оценке разрешить изменение масштаба, разница в ошибке сокращается с 21 см\nдо 7 мм. На А остаётся 11 см. Без штатной поправки +1,5 пикселя последняя версия выигрывает\nна обоих участках, при этом абсолютные ошибки резко растут.')
note(.148,'Граница вывода','Это CPU-эксперимент с фиксированными глубиной и вращением. В архиве окно из 12 кадров,\nв Balanced — 10. Изменение APE полного TWIG на других поездках пока неизвестно.')
finish()
start('ОКНО COTRACKER3','Ошибки соседних оценок сильно связаны','Берём только полные истории. В каждой паре сравниваем первую и последнюю версию\nодной точки при фиксированном интервале между исходным и целевым кадрами.')
a=ax(.128,.56,.792,.205);title(a,'Изменение средней абсолютной ошибки поперёк эпиполярной линии')
a.axhline(0,color=N,lw=1)
for key,c,off,lab in [('ct3',B,-.09,'Участок А'),('hold',G,.09,'Участок Б')]:
    z=[r for r in read('age')if r['key']==key];y=arr(z,'mae_gap')
    a.errorbar(arr(z,'age')+off,y,yerr=[y-arr(z,'gap_lo'),arr(z,'gap_hi')-y],fmt='o',ms=5,capsize=3,color=c,label=lab)
a.legend(loc='lower left',frameon=False,ncol=2);a.set_ylabel('Последняя минус первая, пикс.');a.set_xlabel('Интервал между кадрами, шагов по 0,12 с');a.set_xticks(range(1,10))
note(.474,'При коротком интервале первая версия точнее','Для интервала в 1–3 кадра на участке Б ошибка выросла с 0,689 до 0,776 пикселя по 6 535\nнаблюдениям. При интервале в 8–9 кадров знак эффекта на Б меняется. На А преимущество\nпоследней версии на длинных интервалах неубедительно.')
note(.344,'Почему нельзя делить дисперсию на число версий','Ранговая корреляция знаковых ошибок соседних версий от 0,91 до 0,95. Между первой\nи последней она составляет 0,80–0,93. Все версии разделяют часть исходных изображений,\nа также погрешность эталонной геометрии. Повторы дают мало независимой информации.')
note(.213,'Какие причины пока не разделены','Окно сдвигается на два кадра. Вместе меняются положение запроса, положение целевого\nкадра и объём доступного будущего контекста. По этому архиву нельзя разделить их вклад.\nИнтервалы на графике получены повторной выборкой двухсекундных блоков. На участке Б\nвсего шесть блоков. Разброс между поездками оценить по ним нельзя.')
finish()
start('ПРОВЕРКА ПРИЧИНЫ','Где теряется длина пути','Вычитаем сдвиг изображения из-за поворота камеры. В статичной сцене оставшееся\nдвижение точки вдоль эпиполярной линии связано с переносом камеры и глубиной.')
a=ax(.094,.578,.815,.192)
a.set_xlim(0,10);a.set_ylim(0,3.8);a.axis('off')
a.plot([.55,9.5],[1,1],c=S,ls='--',lw=1)
a.annotate('',(9.55,1),(.55,1),arrowprops=dict(arrowstyle='->',color=S))
a.plot([1],[1],marker='o',ms=8,c=N);a.text(1,.54,'После поворота',ha='center',size=10)
a.plot([8.2],[1],marker='o',ms=9,c=G);a.text(8.2,.54,'Первая версия',ha='center',size=10,c=G,weight='bold')
a.plot([5.5],[2.65],marker='o',ms=9,c=O);a.text(5.5,3.06,'Последняя версия',ha='center',size=10,c=O,weight='bold')
a.annotate('',(5.5,1),(8.2,1),arrowprops=dict(arrowstyle='->',lw=2,color=O))
a.annotate('',(5.5,2.65),(5.5,1),arrowprops=dict(arrowstyle='->',lw=2,color=B))
a.text(6.88,1.3,'Вдоль',color=O,ha='center',weight='bold');a.text(5.25,1.94,'Поперёк',color=B,ha='right',weight='bold')
a.text(.1,3.1,'Схема',c=S,size=9)
a=ax(.115,.339,.807,.168);title(a,'Участок Б    /    какую часть сдвига добавили к первой версии')
bars(a,[value('controls','ape',key='pathB',test='primary',method=m)for m in ['first','across_only','along_only','latest']],['Без сдвига','Только поперёк','Только вдоль','Весь сдвиг'],[G,B,O,S],3)
a.set_ylabel('APE RMSE, м')
note(.271,'Продольная часть воспроизводит почти весь рост APE','Среди 8 648 повторных наблюдений на Б поздний пересмотр сокращает параллакс в 61 %\nслучаев. Медиана сдвига −0,28 пикселя, среднее −0,89. На А доля составляет 60 %.\nЗдесь направление определено по эталонным позам только для диагностики.')
note(.142,'Проверка по самим изображениям','На 3 121 согласованном совпадении Б расстояние до оценки Лукаса — Канаде почти одинаково\nдля первой и последней версий, 2,67 и 2,65 пикселя. Истинных координат точек у нас нет.')
finish()
start('МОДЕЛЬ И РЕШЕНИЕ','Что даёт учёт корреляции','По участку А оценили совместный разброс ошибок для каждого интервала между кадрами.\nНа Б применили эти параметры без подбора. Обе части поездки уже изучались раньше.')
for x,fil,col,kw,h in [(.109,'pixel','mae',dict(group='all'),'Ошибка поперёк линии, пикс.'),(.58,'axes','mean',dict(rotation='gyro'),'Ошибка оси переноса, °')]:
    a=ax(x,.565,.35,.187);title(a,h)
    bars(a,[value(fil,col,key='hold',method=m,**kw) for m in methods],labels,cols,3)
note(.483,'Что именно измеряет ошибка в пикселях','Для каждой версии знаем расстояние до линии, на которой должна лежать точка. Вдоль линии\nона может смещаться без штрафа. Поэтому минимум ошибки слева на 16 797 наблюдениях\nне гарантирует лучший угол справа на 340 парах кадров и лучший масштаб на траектории.')
note(.352,'Как учитывается зависимость','Пусть K — матрица разброса версий в распределении Стьюдента с четырьмя степенями\nсвободы. Умножаем каждую координату на вес из вектора w и складываем. Общая ошибка\nверсий остаётся даже после усреднения.')
tx(.24,.244,r'$w = K^{-1}\mathbf{1}\,/\,(\mathbf{1}^{T}K^{-1}\mathbf{1}) \qquad \hat{u}=\sum_i w_i\,u_i$',B,15)
note(.174,'Решение для TWIG','Расчётный 68%-й интервал накрыл 83 % поперечных ошибок на Б. Модель переоценивает\nнеопределённость. Проверять в полном графе стоит простой выбор первой видимой версии\nпри сохранении последней маски. До проверки на других поездках оставляем Balanced как есть.')
finish()
pdf.close()
