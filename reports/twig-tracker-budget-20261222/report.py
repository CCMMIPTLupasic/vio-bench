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
pdf=PdfPages('TWIG-tracker.pdf')
def row(name,**kw):
    return next(r for r in read(name) if all(r[k]==v for k,v in kw.items()))
def value(file,mode):
    return float(row(file,rotation='gyro',group='all',prior='equal',method=mode)['mean'])
start('ОШИБКА ТРЕКЕРА','Какую оценку CoTracker3 брать в граф',
      'В перекрывающихся окнах видео трекер несколько раз уточняет координаты одной точки\nв одном и том же кадре. TWIG использует последнюю оценку и учитывает разброс остальных.')
metric(.062,.792,'−10,4%','Средняя ошибка оси шага')
metric(.397,.792,'213 / 340','Пар с улучшением',B)
metric(.699,.792,'9,48 с','Проверочный отрезок',S)
tx(.062,.68,'Угловая ошибка при вращении по гироскопу, градусы',N,13,True)
tx(.062,.64,'■  Последняя оценка',S,10,True)
tx(.37,.64,'■  Среднее оценок',B,10,True)
tx(.68,.64,'■  Первая видимая',G,10,True)
g=ax(.336,.406,.541,.204)
for j,(mode,col) in enumerate([('latest',S),('mean',B),('first',G)]):
    y=np.arange(2)+(j-1)*.243
    v=[value(file,mode) for file in ('direction','hold_direction')]
    g.barh(y,v,height=.20,color=col)
    for a,b in zip(y,v):g.text(b+.008,a,fmt(b,3)+'°',va='center',color=col,weight='bold')
g.set(yticks=[0,1],yticklabels=['3,96–28,32 с\n577 пар · поиск гипотезы','28,92–38,40 с\n340 пар · проверка'],ylim=(1.47,-.47),xlim=(0,.61))
g.grid(axis='y',visible=False)
note(.351,'Что меняется при выборе первой оценки',
     'На проверочном отрезке стало на 205 меньше отклонений от эпиполярной линии свыше 3 пикселей.\nПервая оценка исправила 528 случаев и испортила 323. Положение на линии всё ещё может быть\nошибочным. Все методы получили одни и те же видимые точки и показания гироскопа.')
note(.217,'Что ещё предстоит проверить',
     'В расчёте участвовали 16 797 наблюдений минимум с двумя видимыми оценками. Если добавить\nточки с одной оценкой, средняя угловая ошибка снижается с 0,389° до 0,358°. Оба отрезка взяты\nиз старого кэша Tree Tunnel. Пары кадров пересекаются. Двухкадровая оценка не измеряет\nнакопленную ошибку траектории, длину шага или знак направления.')
tx(.062,.089,'В прототипе видимость задаёт последняя оценка. Меняется только выбор координат доступной точки.',S,9.3)
finish()
start('ДИАГНОСТИКА KLT','Почему я бы остановил подбор весов KLT',
      'В TWIG вспомогательные точки KLT помогают уточнять движение и масштаб. Здесь проверяем,\nсильно ли они ограничивают точность, пока выход основного нейросетевого графа фиксирован.')
tx(.062,.79,'Tree Tunnel   /   APE после совмещения без изменения масштаба, м',N,12,True)
g=ax(.448,.542,.447,.196)
base=float(row('budget',config='twig',model='base')['ape'])
veto=float(row('cycle',config='twig',model='veto')['ape'])
sh=arr(read('random'),'ape')
v=[base,float(row('budget',config='twig',model='large')['ape']),float(row('budget',config='twig',model='cross')['ape']),veto,np.median(sh)]
for j,val in enumerate(v):
    color=[S,O,O,G,B][j]
    if j==4:g.plot([sh.min(),sh.max()],[j,j],c=B,lw=2)
    g.scatter(val,j,c=color,s=42,zorder=4)
    g.text(val+.002 if j!=4 else sh.max()+.002,j,fmt(val,4),color=color,size=9.6,va='center',weight='bold')
g.set(yticks=range(5),yticklabels=['Исходный TWIG','Убрали отклонения > 1 пикселя по GT','Убрали все поперечные отклонения по GT','Убрали спорные треки по стереопаре','Случайное удаление · медиана'],xlim=(1.27,1.35),ylim=(4.53,-.55))
g.grid(axis='y',visible=False)
tx(.062,.488,'Синий отрезок охватывает 40 случайных удалений. В 21 случае APE оказалась не хуже, чем при\nпроверке по стереопаре. GT — эталонная поза для диагностики. Она не даёт истинных координат\nпикселя вдоль эпиполярной линии. Ошибки глубины и трекера по этой оси здесь неразделимы.',S,9.8)
note(.372,'На Grove известна истинная позиция каждого пикселя',
     'В двух парах Grove2 и Grove3 после проверки возврата осталось 193 промаха больше пикселя\nиз 1 213 точек. Даже зная ответ и выбирая лучший прошедший проверку трек из окон 9, 17 и 25,\nможно исправить лишь 28. При старте из правильной точки KLT с окном 17 × 17 на полном\nразрешении снова ошибся в 180 из этих 193 случаев.')
note(.213,'Критерий для следующего опыта',
     'Повторить один и тот же полный прогон TWIG с первой и последней оценками CoTracker3.\nПри смене координат заново брать глубину. Проверять APE, 95-й процентиль ошибки и число\nопубликованных поз на нескольких записях. Если локальный выигрыш не переходит в траекторию,\nсохранить текущий вариант и закрыть гипотезу о выборе координат.')
finish()
pdf.close()
